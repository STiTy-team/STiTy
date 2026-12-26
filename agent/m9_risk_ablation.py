"""M9 Ablation: Fit & evaluate <20-parameter monotonic logistic risk policy (9 params total)
on real streaming traces (trace_ns_bf16.jsonl in-domain + trace_v3_fp16.jsonl OOD transfer).

Tests:
  - H1: Multi-signal LOSO CV AUROC beats every individual signal.
  - H2: Delay saved (s/sentence) at matched error rate (<=2%, <=5%) beats confidence alone.
  - H3: Zero-shot OOD transfer from ns_bf16 -> v3_fp16 + conformal calibration error check.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "agent"))

import replay_lab
from core.pipeline.divergence import classify_divergence
from core.pipeline.risk_policy import MonotonicRiskPolicy, RiskSignals, conformal_threshold, signals_from_raw

FEAT_NAMES = ("inv_margin", "inv_confidence", "divergence", "edge_prox", "disagreement", "freshness")


def build_dataset(trace_path: str) -> list[dict]:
    utts = replay_lab.load_utterances([trace_path])
    _, _, _, _, candidates = replay_lab.analyze_flicker_and_ceiling(utts)
    # Attach beam divergence score from original step records
    div_lookup = {}
    for (_, scene, utt_id), steps in utts.items():
        for s_idx, rec in enumerate(steps):
            b1 = [x["t"] for x in rec.get("beam1") or []]
            b2 = rec.get("beam2") or []
            div_lookup[(scene, utt_id, s_idx)] = classify_divergence(b1, b2, rec.get("beam_diff")).score

    rows = []
    for c in candidates:
        div_s = div_lookup.get((c["scene"], c["utt"], c["step"]), 0.0)
        if not c["b2_bare"]:
            div_s = max(div_s, 0.45)
        sig = signals_from_raw(
            min_margin=c["min_margin"],
            mean_logprob=c["mean_lp"],
            divergence=div_s,
            edge_dist_sec=c["edge_dist"] if c["edge_dist"] >= 0 else 0.5,
            agreement_count=c["n_exact"],
            overlap_prob=0.0,
            acoustic_risk=0.0,
            word_age_sec=c["age_sec"],
        )
        rows.append({
            "scene": c["scene"],
            "utt": c["utt"],
            "g_end": c["g_end"],
            "step": c["step"],
            "saved_sec": c["saved_sec"],
            "err": 0 if c["safe_bare"] else 1,
            "sig": sig,
            "x": (sig.inv_margin, sig.inv_confidence, sig.divergence, sig.edge_prox, sig.disagreement, sig.freshness),
        })
    return rows


def auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def fit_monotonic_logistic(rows: list[dict], *, steps: int = 450, lr: float = 0.25, l2: float = 0.02) -> tuple[list[float], float]:
    n_f = 6
    w = [0.2] * n_f
    b = -2.0
    n = max(1, len(rows))
    for _ in range(steps):
        gw = [l2 * wi for wi in w]
        gb = 0.0
        for r in rows:
            z = max(-18.0, min(18.0, b + sum(wi * xi for wi, xi in zip(w, r["x"]))))
            p = 1.0 / (1.0 + math.exp(-z))
            diff = p - r["err"]
            for i, xi in enumerate(r["x"]):
                gw[i] += diff * xi / n
            gb += diff / n
        # Projected gradient keeps every weight non-negative (strict monotonicity!)
        w = [max(0.0, wi - lr * gwi) for wi, gwi in zip(w, gw)]
        b -= lr * gb
    return w, b


def predict(rows: list[dict], w: list[float], b: float) -> list[float]:
    out = []
    for r in rows:
        z = max(-18.0, min(18.0, b + sum(wi * xi for wi, xi in zip(w, r["x"]))))
        out.append(1.0 / (1.0 + math.exp(-z)))
    return out


def latency_at_error_budget(rows: list[dict], scores: list[float], max_err: float) -> dict:
    best = {"err_rate": 0.0, "fired": 0, "avg_save": 0.0, "tot_save": 0.0, "thr": 0.0}
    # Thresholds come from each score's own quantiles: a fixed 0.025 grid starts above the useful range
    # of the confidence score and made it look like it never fires.
    ordered = sorted(set(scores))
    for thr in sorted({ordered[i * (len(ordered) - 1) // 300] for i in range(301)}):
        first = {}
        for r, s in zip(rows, scores):
            key = (r["scene"], r["utt"], r["g_end"])
            if key not in first and s <= thr:
                first[key] = r
        if not first:
            continue
        vals = list(first.values())
        er = sum(v["err"] for v in vals) / len(vals)
        tot = sum(v["saved_sec"] for v in vals)
        if er <= max_err and tot >= best["tot_save"]:
            best = {"err_rate": round(er, 4), "fired": len(vals), "avg_save": round(mean(v["saved_sec"] for v in vals), 3), "tot_save": round(tot, 1), "thr": round(thr, 4)}
    return best


def main() -> None:
    ns_rows = build_dataset(str(ROOT / "agent/logs/trace_ns_bf16.jsonl"))
    v3_rows = build_dataset(str(ROOT / "agent/logs/trace_v3_fp16.jsonl"))
    print(f"Loaded candidates: ns_bf16={len(ns_rows)} (err={sum(r['err'] for r in ns_rows)}), v3_fp16={len(v3_rows)} (err={sum(r['err'] for r in v3_rows)})")

    # H1: Leave-One-Scene-Out CV on v3_fp16 (larger sample, 4 independent videos!)
    scenes = sorted({r["scene"] for r in v3_rows})
    cv_preds = []
    cv_labels = []
    for sc in scenes:
        tr = [r for r in v3_rows if r["scene"] != sc]
        te = [r for r in v3_rows if r["scene"] == sc]
        w_f, b_f = fit_monotonic_logistic(tr)
        cv_preds.extend(predict(te, w_f, b_f))
        cv_labels.extend(r["err"] for r in te)
    h1_multi = round(auroc(cv_preds, cv_labels), 4)
    single_aucs = {name: round(auroc([r["x"][i] for r in v3_rows], [r["err"] for r in v3_rows]), 4) for i, name in enumerate(FEAT_NAMES)}
    print(f"\n=== H1: LOSO CV AUROC ON v3_fp16 ===")
    print(f"  MULTI-SIGNAL (7 params, monotonic): {h1_multi:.4f}")
    for k, v in sorted(single_aucs.items(), key=lambda kv: -kv[1]):
        print(f"  single {k:16s}: {v:.4f}")

    # H2: Latency saved at matched error budget (<=2% and <=5%) on v3_fp16
    conf_scores = [r["x"][1] for r in v3_rows]
    # Reorder cv_preds back to v3_rows order for fair threshold sweep
    w_all_ns, b_all_ns = fit_monotonic_logistic(ns_rows)
    ood_preds_v3 = predict(v3_rows, w_all_ns, b_all_ns)
    print(f"\n=== H2: DELAY SAVED AT MATCHED ERROR (v3_fp16 OOD, trained ONLY on ns_bf16!) ===")
    h2 = {}
    for budget in (0.02, 0.05):
        c_res = latency_at_error_budget(v3_rows, conf_scores, budget)
        m_res = latency_at_error_budget(v3_rows, ood_preds_v3, budget)
        h2[f"err_{int(budget*100)}pct"] = {"conf_only": c_res, "monotonic_ood": m_res}
        print(f"  budget<={budget:.0%} | conf_only: fired={c_res['fired']} tot={c_res['tot_save']}s err={c_res['err_rate']:.1%} | multi_OOD: fired={m_res['fired']} tot={m_res['tot_save']}s err={m_res['err_rate']:.1%}")

    # H3: Zero-shot OOD Transfer ns_bf16 -> v3_fp16 + conformal check
    h3_auc = round(auroc(ood_preds_v3, [r["err"] for r in v3_rows]), 4)
    ns_preds = predict(ns_rows, w_all_ns, b_all_ns)
    conf_thr_05 = conformal_threshold(ns_preds, [r["err"] for r in ns_rows], alpha=0.05)
    ood_accepted = [r for r, s in zip(v3_rows, ood_preds_v3) if s <= conf_thr_05]
    ood_acc_err = round(sum(r["err"] for r in ood_accepted) / max(1, len(ood_accepted)), 4)
    print(f"\n=== H3: OOD TRANSFER ns_bf16 -> v3_fp16 ===")
    print(f"  Weights (ns_bf16, 7 params): { {k: round(v, 3) for k, v in zip(FEAT_NAMES, w_all_ns)} } bias={round(b_all_ns, 3)}")
    print(f"  In-domain ns_bf16 AUROC={auroc(ns_preds, [r['err'] for r in ns_rows]):.4f} -> OOD v3_fp16 AUROC={h3_auc:.4f}")
    # conformal_threshold bounds the share of ERRORS that get accepted, not the error rate among accepted.
    n_err = sum(r["err"] for r in v3_rows)
    ood_err_accepted = round(sum(r["err"] for r in ood_accepted) / max(1, n_err), 4)
    print(f"  Share of all errors accepted (the quantity alpha bounds) = {ood_err_accepted:.2%}")
    print(f"  Conformal alpha=0.05 thr={conf_thr_05}: OOD accepted={len(ood_accepted)}/{len(v3_rows)} err={ood_acc_err:.2%}")

    # Also fit combined weights across ns_bf16 for reference (with overlap=0.85, acoustic=0.60 priors)
    report = {
        "counts": {"ns_bf16": len(ns_rows), "v3_fp16": len(v3_rows)},
        "h1_loso_auroc_v3": h1_multi,
        "h1_single_signal_aurocs_v3": single_aucs,
        "h1_beats_best_single": h1_multi > max(single_aucs.values()),
        "h2_latency_at_error_v3_ood": h2,
        "h3_ns_to_v3_ood_auroc": h3_auc,
        "h3_conformal_alpha05": {"thr": conf_thr_05, "ood_accepted": len(ood_accepted), "ood_err_rate": ood_acc_err, "ood_share_of_errors_accepted": ood_err_accepted, "held_out_of_domain": ood_err_accepted <= 0.05},
        "fitted_weights_ns": {k: round(v, 4) for k, v in zip(FEAT_NAMES, w_all_ns)},
        "fitted_bias_ns": round(b_all_ns, 4),
    }
    out = ROOT / "agent/logs/m9_risk_ablation_fixed.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nWROTE {out}")


if __name__ == "__main__":
    main()
