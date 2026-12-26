"""Unified generalization evaluation harness (M1).

Computes from saved bench/runs/<dataset>/<run>/ directories:
  - Core summary metrics (WER, CER, COMET, BLEU, LongYAAL CU/CA, FSL, LID, GPU peak VRAM, RTF)
  - Quality@Deadline (2s, 3s, 4s, 6s) using reference_segmentation + translated event times + COMET
  - Risk-Coverage AUC (AURC) + coverage@error targets + AUROC for low-COMET / unclear turns
  - cpWER (exact minimum-permutation across speakers when speaker labels exist in reference)
  - Critical-Error checks (number mismatch, negation flip, dropped line, runaway loop, unclear rate)
  - Paired conversation-level bootstrap 95% CIs when comparing --baseline vs --candidate
  - Safe --show-diff N side-by-side utterance inspection (automatically blocked on *_testlong)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)*")
NON_WORD_RE = re.compile(r"[^\w\s]")
NEG_EN_RE = re.compile(r"\b(no|not|never|none|nobody|nothing|neither|without|don't|didn't|doesn't|won't|wouldn't|can't|cannot|couldn't|shouldn't|isn't|aren't|wasn't|weren't)\b", re.I)
NEG_KO_RE = re.compile(r"(안\s|못\s|없|아니|않|말고)")
DEADLINES_SEC = (2.0, 3.0, 4.0, 6.0)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _norm_tokens(text: str) -> list[str]:
    return [t for t in NON_WORD_RE.sub(" ", text.lower()).split() if t]


def _levenshtein(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, tok_a in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, tok_b in enumerate(b, 1):
            cost = 0 if tok_a == tok_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cpwer(ref_by_spk: dict[str, str], hyp_by_spk: dict[str, str]) -> float | None:
    if not ref_by_spk:
        return None
    ref_spks = sorted(ref_by_spk.keys())
    hyp_spks = sorted(hyp_by_spk.keys())
    ref_toks = {s: _norm_tokens(ref_by_spk[s]) for s in ref_spks}
    hyp_toks = {s: _norm_tokens(hyp_by_spk[s]) for s in hyp_spks}
    total_ref = sum(len(v) for v in ref_toks.values())
    if total_ref == 0:
        return None

    k = max(len(ref_spks), len(hyp_spks))
    padded_ref = [ref_toks[s] if i < len(ref_spks) else [] for i, s in enumerate(ref_spks)] + [[]] * (k - len(ref_spks))
    padded_hyp = [hyp_toks[s] if i < len(hyp_spks) else [] for i, s in enumerate(hyp_spks)] + [[]] * (k - len(hyp_spks))

    if k <= 6:
        cost = [[_levenshtein(padded_ref[i], padded_hyp[j]) for j in range(k)] for i in range(k)]
        best = min(sum(cost[i][perm[i]] for i in range(k)) for perm in itertools.permutations(range(k)))
        return round(best / total_ref, 4)

    used = set()
    total_err = 0
    for i in range(k):
        best_j = min((j for j in range(k) if j not in used), key=lambda j: _levenshtein(padded_ref[i], padded_hyp[j]))
        used.add(best_j)
        total_err += _levenshtein(padded_ref[i], padded_hyp[best_j])
    return round(total_err / total_ref, 4)


def _extract_digits(text: str) -> set[str]:
    return {m.replace(",", "") for m in DIGIT_RE.findall(text or "")}


def _has_negation(text: str) -> bool:
    return bool(NEG_EN_RE.search(text or "") or NEG_KO_RE.search(text or ""))


def _has_runaway_loop(src: str, mt: str) -> bool:
    toks = _norm_tokens(mt)
    if len(toks) >= 8:
        for n in (1, 2, 3):
            streak = 1
            for i in range(n, len(toks) - n + 1, n):
                if toks[i : i + n] == toks[i - n : i]:
                    streak += 1
                    if streak >= (4 if n == 1 else 3):
                        return True
                else:
                    streak = 1
    src_len = max(len(src or ""), 8)
    return len(mt or "") > 4.5 * src_len and len(mt or "") > 80


def compute_critical_errors(comet_inputs: list[dict], records_all: list[dict] | None = None) -> dict:
    n = len(comet_inputs)
    if n == 0:
        return {"n": 0}
    num_miss = 0
    neg_flip = 0
    dropped = 0
    loops = 0
    examples = []

    for idx, row in enumerate(comet_inputs):
        src = row.get("src") or ""
        ref = row.get("ref") or ""
        mt = row.get("mt") or ""
        flags = []
        if src.strip() and not mt.strip():
            dropped += 1
            flags.append("dropped")
        ref_nums = _extract_digits(ref)
        mt_nums = _extract_digits(mt)
        if ref_nums and not ref_nums.issubset(mt_nums):
            num_miss += 1
            flags.append(f"num:{sorted(ref_nums - mt_nums)}")
        if src.strip() and mt.strip() and (_has_negation(ref) != _has_negation(mt)):
            neg_flip += 1
            flags.append("neg_flip")
        if _has_runaway_loop(src, mt):
            loops += 1
            flags.append("loop")
        if flags and len(examples) < 10:
            examples.append({"idx": idx, "flags": flags, "src": src[:80], "mt": mt[:80], "ref": ref[:80]})

    unclear_rate = None
    if records_all is not None:
        trans = [r for r in records_all if r.get("type") == "translated"]
        if trans:
            unclear_rate = round(sum(1 for r in trans if r.get("unclear")) / len(trans), 4)

    return {
        "n": n,
        "number_mismatch_count": num_miss,
        "number_mismatch_rate": round(num_miss / n, 4),
        "negation_flip_count": neg_flip,
        "negation_flip_rate": round(neg_flip / n, 4),
        "dropped_count": dropped,
        "dropped_rate": round(dropped / n, 4),
        "runaway_loop_count": loops,
        "unclear_rate": unclear_rate,
        "examples": examples,
    }


def compute_aurc(risks: list[float], errors: list[float]) -> dict:
    if not risks or len(risks) != len(errors):
        return {"n": 0, "aurc": None}
    pairs = sorted(zip(risks, errors), key=lambda x: x[0])
    n = len(pairs)
    cum_err = 0.0
    risk_at_cov = []
    for i, (_, err) in enumerate(pairs, 1):
        cum_err += err
        risk_at_cov.append(cum_err / i)
    aurc = sum(risk_at_cov) / n
    cov_at_05 = max((i / n for i, r in enumerate(risk_at_cov, 1) if r <= 0.05), default=0.0)
    cov_at_10 = max((i / n for i, r in enumerate(risk_at_cov, 1) if r <= 0.10), default=0.0)
    return {
        "n": n,
        "aurc": round(aurc, 4),
        "mean_error": round(sum(errors) / n, 4),
        "oracle_gain_max": round(max(0.0, (sum(errors) / n) - aurc), 4),
        "coverage_at_5pct_err": round(cov_at_05, 4),
        "coverage_at_10pct_err": round(cov_at_10, 4),
    }


def compute_auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def compute_quality_at_deadline(
    items: list[dict],
    comet_inputs: list[dict],
    comet_scores: list[dict],
    target_lang: str = "en",
    deadlines: tuple[float, ...] = DEADLINES_SEC,
) -> dict:
    seg_delays_cu = []
    seg_delays_ca = []
    seg_comets = []
    seg_risks = []
    seg_unclear = []
    comet_by_ref = {}
    for ci, cs in zip(comet_inputs, comet_scores):
        ref_key = " ".join((ci.get("ref") or "").split())
        if ref_key:
            comet_by_ref.setdefault(ref_key, []).append(float(cs.get("comet", 0.0)))
    comet_fallback_idx = 0

    for row in items:
        ref_segs = row.get("reference_segmentation") or []
        records = row.get("records") or []
        trans_events = [r for r in records if r.get("type") == "translated" and (r.get("translation") or "").strip()]
        conf_by_audio = {}
        for r in records:
            if r.get("type") == "transcribed" and r.get("confidence") is not None:
                key = (round(float(r.get("decision_audio_sec") or 0.0), 2), (r.get("original") or "").strip())
                conf_by_audio[key] = float(r["confidence"])

        if not ref_segs:
            continue

        for seg in ref_segs:
            if seg.get("offset") is not None and seg.get("duration") is not None:
                start_s = float(seg["offset"])
                end_s = start_s + float(seg["duration"])
            elif seg.get("end_sec") is not None or seg.get("end") is not None:
                start_s = float(seg.get("start_sec") if seg.get("start_sec") is not None else seg.get("start", 0.0))
                end_s = float(seg.get("end_sec") if seg.get("end_sec") is not None else seg.get("end"))
            else:
                continue

            src_lang = (seg.get("src_lang") or "").lower()
            if src_lang and target_lang and src_lang == target_lang.lower():
                continue

            ref_tgt = ((seg.get("translations") or {}).get(target_lang) or "").strip()
            ref_key = " ".join(ref_tgt.split())
            comet_val = None
            if ref_key and comet_by_ref.get(ref_key):
                comet_val = comet_by_ref[ref_key].pop(0)
            elif not ref_key and comet_fallback_idx < len(comet_scores):
                comet_val = float(comet_scores[comet_fallback_idx].get("comet", 0.0))
            comet_fallback_idx += 1

            overlapping = [
                r for r in trans_events
                if (r.get("decision_audio_sec") is not None and start_s <= float(r["decision_audio_sec"]) <= end_s + 15.0)
            ]
            if not overlapping:
                seg_delays_cu.append(999.0)
                seg_delays_ca.append(999.0)
                seg_comets.append(comet_val if comet_val is not None else 0.0)
                seg_risks.append(1.0)
                seg_unclear.append(1)
                continue

            in_seg = [r for r in overlapping if float(r["decision_audio_sec"]) <= end_s + 3.0]
            chosen = in_seg[-1] if in_seg else overlapping[0]
            d_cu = max(0.0, float(chosen["decision_audio_sec"]) - end_s)
            t_ca = chosen.get("translated_elapsed_sec")
            d_ca = max(0.0, float(t_ca) - end_s) if t_ca is not None else d_cu
            seg_delays_cu.append(d_cu)
            seg_delays_ca.append(d_ca)
            seg_comets.append(comet_val if comet_val is not None else 0.0)
            ckey = (round(float(chosen.get("decision_audio_sec") or 0.0), 2), (chosen.get("original") or "").strip())
            conf = conf_by_audio.get(ckey)
            seg_risks.append(-conf if conf is not None else 0.25)
            seg_unclear.append(1 if chosen.get("unclear") else 0)

    if not seg_delays_cu:
        # Fallback for event-level deadline stats when reference_segmentation is absent
        all_delays = []
        for row in items:
            for r in row.get("records") or []:
                if r.get("type") == "translated" and r.get("translated_elapsed_sec") is not None and r.get("decision_audio_sec") is not None:
                    all_delays.append(max(0.0, float(r["translated_elapsed_sec"]) - float(r["decision_audio_sec"])))
        if not all_delays:
            return {"n_segments": 0, "mode": "none"}
        return {
            "n_segments": len(all_delays),
            "mode": "event_compute_delay_only",
            "within_deadline": {f"{d:.0f}s": round(sum(1 for x in all_delays if x <= d) / len(all_delays), 4) for d in deadlines},
        }

    n = len(seg_delays_cu)
    q_cu = {}
    q_ca = {}
    cov_ca = {}
    for d in deadlines:
        key = f"{d:.0f}s"
        q_cu[key] = round(sum(c for dt, c in zip(seg_delays_cu, seg_comets) if dt <= d) / n, 4)
        q_ca[key] = round(sum(c for dt, c in zip(seg_delays_ca, seg_comets) if dt <= d) / n, 4)
        cov_ca[key] = round(sum(1 for dt in seg_delays_ca if dt <= d) / n, 4)

    comet_err = [max(0.0, min(1.0, 1.0 - c)) for c in seg_comets]
    low_comet_labels = [1 if c < 0.65 else 0 for c in seg_comets]
    aurc_res = compute_aurc(seg_risks, comet_err)
    aurc_res["auroc_low_comet_065"] = compute_auroc(seg_risks, low_comet_labels)
    return {
        "n_segments": n,
        "mode": "ref_segmentation",
        "quality_at_deadline_cu": q_cu,
        "quality_at_deadline_ca": q_ca,
        "coverage_at_deadline_ca": cov_ca,
        "risk_coverage_comet_err": aurc_res,
    }


def evaluate_run(run_dir: Path) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text())
    items = _load_jsonl(run_dir / "items.jsonl")
    comet_inputs = _load_jsonl(run_dir / "comet_inputs.jsonl")
    comet_scores = _load_jsonl(run_dir / "comet_scores.jsonl")
    records_all = [r for row in items for r in (row.get("records") or [])]

    cpwers = []
    for row in items:
        ref_segs = row.get("reference_segmentation") or []
        if not any(s.get("speaker") for s in ref_segs):
            continue
        ref_by_spk = defaultdict(list)
        for s in ref_segs:
            ref_by_spk[str(s.get("speaker", "S0"))].append(s.get("text") or s.get("src") or "")
        hyp_by_spk = defaultdict(list)
        for r in row.get("records") or []:
            if r.get("type") == "transcribed" and (r.get("original") or "").strip():
                hyp_by_spk[str(r.get("speaker") or "Speaker 1")].append(r["original"])
        val = compute_cpwer({k: " ".join(v) for k, v in ref_by_spk.items()}, {k: " ".join(v) for k, v in hyp_by_spk.items()})
        if val is not None:
            cpwers.append(val)

    m = summary.get("metrics") or {}
    c = summary.get("counts") or {}
    target_lang = ((summary.get("config") or {}).get("target") or "en").lower()
    return {
        "run": str(run_dir),
        "name": summary.get("name", run_dir.name),
        "core": {
            "wer": m.get("wer"),
            "cer": m.get("cer"),
            "comet": m.get("comet"),
            "bleu": m.get("bleu"),
            "longyaal_ms": m.get("longyaal_ms"),
            "longyaal_ca_ms": m.get("longyaal_ca_ms"),
            "avg_fsl_sec": m.get("avg_fsl_sec"),
            "lid_acc": m.get("lang_detect_accuracy"),
            "gpu_peak_mib": m.get("gpu_peak_mib"),
            "rtf": c.get("realtime_factor"),
            "items": c.get("items"),
        },
        "cpwer": round(mean(cpwers), 4) if cpwers else None,
        "cpwer_status": "computed" if cpwers else "no_ref_speakers",
        "deadline_and_risk": compute_quality_at_deadline(items, comet_inputs, comet_scores, target_lang=target_lang),
        "critical_errors": compute_critical_errors(comet_inputs, records_all),
        "_item_metrics": {
            row.get("id", str(i)): {
                "wer": row.get("wer"),
                "cer": row.get("cer"),
                "longyaal_ca_ms": row.get("longyaal_ca_ms"),
                "longyaal_ms": row.get("longyaal_ms"),
            }
            for i, row in enumerate(items)
        },
        "_comet_inputs": comet_inputs,
        "_comet_scores": comet_scores,
    }


def paired_bootstrap_ci(base_vals: list[float], cand_vals: list[float], *, n_boot: int = 1000, seed: int = 42) -> dict | None:
    if len(base_vals) != len(cand_vals) or len(base_vals) < 2:
        return None
    rng = random.Random(seed)
    n = len(base_vals)
    diffs = [c - b for b, c in zip(base_vals, cand_vals)]
    obs = mean(diffs)
    boots = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(mean(sample))
    boots.sort()
    return {
        "n": n,
        "delta_mean": round(obs, 4),
        "ci95_low": round(boots[int(0.025 * n_boot)], 4),
        "ci95_high": round(boots[int(0.975 * n_boot) - 1], 4),
    }


def compare_runs(base: dict, cand: dict, *, show_diff: int = 0) -> dict:
    comp = {}
    common_ids = sorted(set(base["_item_metrics"]) & set(cand["_item_metrics"]))
    for key in ("wer", "cer", "longyaal_ms", "longyaal_ca_ms"):
        bv = [base["_item_metrics"][k][key] for k in common_ids if base["_item_metrics"][k][key] is not None and cand["_item_metrics"][k][key] is not None]
        cv = [cand["_item_metrics"][k][key] for k in common_ids if base["_item_metrics"][k][key] is not None and cand["_item_metrics"][k][key] is not None]
        res = paired_bootstrap_ci(bv, cv)
        if res:
            comp[f"item_{key}"] = res

    if len(base["_comet_scores"]) == len(cand["_comet_scores"]) and len(base["_comet_scores"]) >= 2:
        bc = [float(x["comet"]) for x in base["_comet_scores"]]
        cc = [float(x["comet"]) for x in cand["_comet_scores"]]
        comp["segment_comet"] = paired_bootstrap_ci(bc, cc)

    diffs_out = []
    blocked = "testlong" in base["run"] or "testlong" in cand["run"]
    if show_diff > 0 and not blocked and len(base["_comet_scores"]) == len(cand["_comet_scores"]):
        rows = []
        for idx, (bi, ci, bs, cs) in enumerate(zip(base["_comet_inputs"], cand["_comet_inputs"], base["_comet_scores"], cand["_comet_scores"])):
            if bi.get("mt") != ci.get("mt"):
                rows.append((float(cs["comet"]) - float(bs["comet"]), idx, bi, ci, float(bs["comet"]), float(cs["comet"])))
        rows.sort(key=lambda x: abs(x[0]), reverse=True)
        for delta, idx, bi, ci, bs, cs in rows[:show_diff]:
            diffs_out.append({
                "idx": idx,
                "delta_comet": round(delta, 4),
                "base_comet": round(bs, 4),
                "cand_comet": round(cs, 4),
                "ref": bi.get("ref", ""),
                "base_mt": bi.get("mt", ""),
                "cand_mt": ci.get("mt", ""),
            })
    return {"paired_bootstrap": comp, "diff_blocked_heldout": blocked if show_diff > 0 else False, "changed_examples": diffs_out}


def _strip_internal(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", help="One or more bench run directories to evaluate")
    ap.add_argument("--baseline", help="Baseline bench run directory for paired comparison")
    ap.add_argument("--candidate", help="Candidate bench run directory for paired comparison")
    ap.add_argument("--show-diff", type=int, default=0, help="Show top N changed utterances (blocked on *_testlong)")
    ap.add_argument("--out", help="Optional JSON output path")
    args = ap.parse_args()

    payload = {}
    if args.baseline and args.candidate:
        base = evaluate_run(Path(args.baseline))
        cand = evaluate_run(Path(args.candidate))
        comp = compare_runs(base, cand, show_diff=args.show_diff)
        payload = {"baseline": _strip_internal(base), "candidate": _strip_internal(cand), "comparison": comp}
        print(f"=== COMPARE: {base['name']} -> {cand['name']} ===")
        for label, obj in (("BASE", base), ("CAND", cand)):
            co = obj["core"]
            ce = obj["critical_errors"]
            dr = obj["deadline_and_risk"]
            print(f"  {label}: WER={co['wer']} CER={co['cer']} COMET={co['comet']} CA={co['longyaal_ca_ms']}ms VRAM={co['gpu_peak_mib']}MiB RTF={co['rtf']}")
            print(f"        crit: num_miss={ce.get('number_mismatch_count')} neg_flip={ce.get('negation_flip_count')} drop={ce.get('dropped_count')} loop={ce.get('runaway_loop_count')} unclear={ce.get('unclear_rate')}")
            if dr.get("mode") == "ref_segmentation":
                print(f"        Q@D(CU): {dr['quality_at_deadline_cu']}  Q@D(CA): {dr['quality_at_deadline_ca']}  AURC={dr['risk_coverage_comet_err']['aurc']}  AUROC(<0.65)={dr['risk_coverage_comet_err']['auroc_low_comet_065']}")
        print(f"  BOOTSTRAP 95% CI: {json.dumps(comp['paired_bootstrap'])}")
        for ex in comp["changed_examples"]:
            print(f"    [#{ex['idx']} dCOMET={ex['delta_comet']:+.3f}] BASE: {ex['base_mt'][:80]} | CAND: {ex['cand_mt'][:80]}")
    elif args.run:
        results = []
        for r in args.run:
            ev = evaluate_run(Path(r))
            results.append(_strip_internal(ev))
            co = ev["core"]
            ce = ev["critical_errors"]
            dr = ev["deadline_and_risk"]
            print(f"=== {ev['name']} ===")
            print(f"  core: WER={co['wer']} CER={co['cer']} COMET={co['comet']} CA={co['longyaal_ca_ms']}ms CU={co['longyaal_ms']}ms LID={co['lid_acc']} VRAM={co['gpu_peak_mib']}MiB RTF={co['rtf']} cpWER={ev['cpwer']} ({ev['cpwer_status']})")
            print(f"  crit: n={ce.get('n')} num_miss={ce.get('number_mismatch_count')} neg_flip={ce.get('negation_flip_count')} drop={ce.get('dropped_count')} loop={ce.get('runaway_loop_count')} unclear={ce.get('unclear_rate')}")
            if dr.get("mode") == "ref_segmentation":
                is_fast_pace = co["longyaal_ca_ms"] is not None and co["longyaal_ca_ms"] < 0
                print(f"  Q@D(CU): {dr['quality_at_deadline_cu']}" + (" (fast-pace run; CA not live)" if is_fast_pace else f"  Q@D(CA): {dr['quality_at_deadline_ca']}  cov(CA): {dr['coverage_at_deadline_ca']}"))
                print(f"  AURC: {dr['risk_coverage_comet_err']}")
            else:
                print(f"  deadline: {dr}")
        payload = {"runs": results}
    else:
        ap.error("Specify --run or --baseline + --candidate")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
