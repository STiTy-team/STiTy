"""M19, after the main comparison: (1) does beam divergence add anything over margin and confidence, (2) does a
limit on the error rate among accepted sentences hold on recordings from another source, (3) word error against
the human transcript and false sentence ends for the main arms. CPU, dev traces only.

(2) picks the loosest limit whose accepted sentences pass a one-sided 90% bound, walking from strict to loose and
stopping at the first failure. "by sentence" uses the exact binomial bound and treats sentences as independent.
"by recording" uses a t bound on per-recording error rates. No assumption-free bound exists over recordings here:
with n recordings the correction alone is 1/(n+1), so a 5% promise needs at least 19.

usage: bench/.venv/bin/python agent/m19_risk_ablations.py --logs <main checkout>/agent/logs --out <json>
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta, t as student

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m19_risk_vs_shipped as m19  # noqa: E402
from bench.metrics import transcription  # noqa: E402

DATA = Path.home() / "Desktop/projects/skkai/datasets"
DELTA = 0.10
MODELS = {
    "margin+confidence": lambda r: r["x"][:2],
    "margin+confidence+divergence": lambda r: (*r["x"][:2], r["div"]),
    "margin+confidence+beam2 differs": lambda r: (*r["x"][:2], r["b2_diff"]),
    "margin+confidence+beam2 differs+divergence": lambda r: (*r["x"][:2], r["b2_diff"], r["div"]),
    "all but divergence": lambda r: (*r["x"][:2], *r["x"][3:]),
    "all six": lambda r: r["x"],
}
PAIRS = (("margin+confidence+divergence", "margin+confidence"),
         ("margin+confidence+beam2 differs", "margin+confidence"),
         ("margin+confidence+beam2 differs+divergence", "margin+confidence+beam2 differs"), ("all six", "all but divergence"))


def auroc(s, y):
    order = np.argsort(s, kind="stable")
    s, y = s[order], y[order]
    _, inv, count = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(count) - (count - 1) / 2)[inv]
    p = y.sum()
    return float((ranks[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p))) if 0 < p < len(y) else float("nan")


def held_out_scores(rows):
    scenes = sorted({r["scene"] for r in rows})
    out = {k: np.zeros(len(rows)) for k in MODELS}
    for sc in scenes:
        tr = [r for r in rows if r["scene"] != sc]
        te = [i for i, r in enumerate(rows) if r["scene"] == sc]
        for k, cols in MODELS.items():
            w, b = m19.fit(tr, cols)
            out[k][te] = np.array([cols(rows[i]) for i in te], float) @ w + b
    return out


def divergence_auroc(rows) -> dict:
    s, y = held_out_scores(rows), np.array([r["err"] for r in rows])
    rng = np.random.default_rng(m19.RNG_SEED)
    res = {"rows": len(rows), "errors": int(y.sum()), "auroc": {k: round(auroc(v, y), 4) for k, v in s.items()}}
    for how, key in (("recording", lambda r: r["scene"]), ("sentence", lambda r: (r["scene"], r["utt"], r["g"]))):
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[key(r)].append(i)
        groups = [np.array(g) for g in groups.values()]
        d = defaultdict(list)
        for _ in range(1000):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            for a, b in PAIRS:
                d[a, b].append(auroc(s[a][idx], y[idx]) - auroc(s[b][idx], y[idx]))
        res[f"gain_ci_{how}"] = {f"{a} minus {b}": [round(float(q), 4) for q in np.nanquantile(v, (0.025, 0.975))] for (a, b), v in d.items()}
    return res


def nested_fold(args):
    name, or_shipped, train, test = args
    tr_base = m19.run_arm(train, m19.SHIPPED)
    return m19.fold(train, test, tr_base, MODELS[name], or_shipped)["rows"]


def accepted(rows, scores, limit):
    first = {}
    for r, s in zip(rows, scores):
        if s <= limit:
            first.setdefault((r["scene"], r["utt"], r["g"]), r)
    return list(first.values())


def upper_sentence(acc, scenes):
    k, n = sum(r["err"] for r in acc), len(acc)
    return 1.0 if k == n else float(beta.ppf(1 - DELTA, k + 1, n - k))


def upper_recording(acc, scenes):
    rates = [np.mean([r["err"] for r in acc if r["scene"] == s] or [1.0]) for s in scenes]
    sd = max(np.std(rates, ddof=1), 1e-9)
    return float(np.mean(rates) + student.ppf(1 - DELTA, len(rates) - 1) * sd / len(rates) ** 0.5)


def safe_limit(rows, scores, alpha, bound):
    scenes = sorted({r["scene"] for r in rows})
    enough = 2 * np.log(DELTA) / np.log(1 - alpha)
    best = None
    for g in np.quantile(scores, np.linspace(0.005, 1, 200)):
        acc = accepted(rows, scores, g)
        if len(acc) < enough:
            continue
        if bound(acc, scenes) > alpha:
            break
        best = float(g)
    return best


def selective(rows_by_scene, plans) -> dict:
    out = {}
    fitted = {}
    for alpha, (how, bound) in itertools.product((0.01, 0.02, 0.05), (("by sentence", upper_sentence), ("by recording", upper_recording))):
        runs = []
        for fit_s, cal_s, test_s in plans:
            if fit_s not in fitted:
                fitted[fit_s] = m19.fit([r for s in fit_s for r in rows_by_scene[s]], m19.RISK)
            w, b = fitted[fit_s]
            take = lambda ss: [r for s in ss for r in rows_by_scene[s]]  # noqa: E731
            cal, test = take(cal_s), take(test_s)
            sc = lambda rows: np.array([r["x"] for r in rows]) @ w + b  # noqa: E731
            limit = safe_limit(cal, sc(cal), alpha, bound)
            if limit is None:
                runs.append(None)
                continue
            acc = accepted(test, sc(test), limit)
            errors = sum(r["err"] for r in acc)
            runs.append({"accepted": len(acc), "errors": errors, "rate": round(errors / max(1, len(acc)), 4),
                         "exact_95_upper": round(float(beta.ppf(0.95, errors + 1, len(acc) - errors)), 4) if len(acc) > errors else 1.0})
        got = [r for r in runs if r]
        out[f"{alpha:.0%} {how}"] = {
            "splits": len(runs), "no_limit_found": runs.count(None),
            "broke_promise": sum(r["rate"] > alpha for r in got),
            "rates": sorted(r["rate"] for r in got), "accepted": sorted(r["accepted"] for r in got),
            "pooled_rate": round(sum(r["errors"] for r in got) / max(1, sum(r["accepted"] for r in got)), 4)}
    return out


def human_wer(utts, runs: dict) -> dict:
    out = {}
    for split, folder, r2 in (("northstar", "northstar-260928", "all"), ("youtube v3 dev", "northstar-v3", None)):
        scenes = sorted({u["scene"] for u in utts if (u["scene"].startswith("scene")) == (split == "northstar")})
        refs = defaultdict(list)
        for line in (DATA / folder / "manifest.jsonl").open():
            r = json.loads(line)
            if r["group"] in scenes:
                refs[r["group"]].append(r)
        out[split] = {}
        for name, texts in runs.items():
            rows = [{"id": s, "src_lang": "+".join(sorted({r["src_lang"] for r in refs[s]})),
                     "reference": " ".join(r["reference"]["transcript"] for r in sorted(refs[s], key=lambda r: r["offset"])),
                     "transcription_output": texts[s]} for s in scenes]
            out[split][name] = round(float(transcription.wer(rows, r2norm=r2)), 4)
    return out


def arm_detail(args):
    """Text and word timing for one arm and one fold, plus what the listener-facing early speak already covers."""
    name, train, test = args
    cols, or_shipped = m19.ARMS.get(name, (None, name == "shipped"))
    rules = m19.SHIPPED if or_shipped else {}
    extra = None
    if cols:
        f = m19.fold(train, test, m19.run_arm(train, m19.SHIPPED), cols, or_shipped)
        extra = lambda x: m19.value(f["model"], cols(x)) <= f["limit"]  # noqa: E731
    texts, word_t, rows = defaultdict(list), [], []
    for u in test:
        run = m19.replay(u, rules, extra)
        texts[u["scene"]] += [w for (w, _), _ in run["out"]]
        a, b = [m19.worker.bare(w) for (w, _), _ in run["out"]], [m19.worker.bare(w) for w, _ in u["final"]]
        for i, j, n in m19.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
            word_t += [u["final_t"][j + d] - run["out"][i + d][1] for d in range(n)]
        rows += m19.score(u, run, use_ready=True)
    return {k: " ".join(v) for k, v in texts.items()}, word_t, rows


LIMITS = (-3.0, -2.8, -2.6, -2.4, -2.2, -2.0, -1.8, -1.6, -1.4, -1.2, -1.0, -0.8)


def tradeoff_fold(args):
    or_shipped, train, test = args
    rules = m19.SHIPPED if or_shipped else {}
    model = m19.fit(m19.candidates(train, rules), m19.RISK)
    return [[m19.run_arm(test, rules, m19.RISK, model, g, use_ready=ready) for ready in (False, True)] for g in LIMITS]


def tradeoff(parts, base, base_ready) -> list[dict]:
    """What each limit would do on the held-out recordings: hindsight, for reading the shape only."""
    out = []
    for i, g in enumerate(LIMITS):
        rows, ready = ([r for p in parts for r in p[i][j]] for j in (0, 1))
        a, b = m19.summary(rows), m19.summary(base)
        out.append({"limit": g, "extra_saved": round(a["saved_per_sentence"] - b["saved_per_sentence"], 3),
                    "extra_saved_incl_early_speak": round(m19.summary(ready)["saved_per_sentence"] - m19.summary(base_ready)["saved_per_sentence"], 3),
                    "wrong": a["wrong"], "false_ends": a["false_ends"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ns, v3 = m19.load(args.logs / "trace_ns_bf16.jsonl"), m19.load(args.logs / "trace_v3_fp16.jsonl")
    both = ns + v3
    scenes = list(dict.fromkeys(u["scene"] for u in both))
    of = {s: [u for u in both if u["scene"] == s] for s in scenes}
    rest = {s: [u for u in both if u["scene"] != s] for s in scenes}
    report = {}

    plain, left = m19.candidates(both, {}), m19.candidates(both, m19.SHIPPED)
    report["divergence_auroc"] = {"all sentence ends": divergence_auroc(plain), "left by shipped rules": divergence_auroc(left)}
    print(json.dumps(report["divergence_auroc"], indent=1))

    shipped = [r for s in scenes for r in m19.run_arm(of[s], m19.SHIPPED)]
    with ProcessPoolExecutor(20) as pool:
        keys = [(k, o) for o in (True, False) for k in MODELS]
        res = list(pool.map(nested_fold, [(k, o, rest[s], of[s]) for k, o in keys for s in scenes]))
        got = {key: [r for part in res[i * len(scenes):(i + 1) * len(scenes)] for r in part] for i, key in enumerate(keys)}
        report["divergence_saving"] = {
            f"{'shipped or ' if o else 'alone '}{k}": {**m19.summary(rows), "vs_shipped": m19.compare(rows, shipped)} for (k, o), rows in got.items()}
        report["divergence_saving_gain"] = {
            f"{'shipped or' if o else 'alone'}: {a} minus {b}": m19.compare(got[a, o], got[b, o]) for o in (True, False) for a, b in PAIRS}
        for k in ("divergence_saving", "divergence_saving_gain"):
            print("==", k)
            for n, v in report[k].items():
                print("  ", n, {x: y for x, y in v.items() if x != "per_recording"})

        names = ["three hearings", "shipped", "shipped or risk", "risk alone", "confidence alone"]
        det = list(pool.map(arm_detail, [(n, rest[s], of[s]) for n in names for s in scenes]))
        curves = list(pool.map(tradeoff_fold, [(o, rest[s], of[s]) for o in (True, False) for s in scenes]))
    shipped_ready = [r for s in scenes for r in m19.run_arm(of[s], m19.SHIPPED, use_ready=True)]
    report["tradeoff"] = {name: tradeoff(curves[i * len(scenes):(i + 1) * len(scenes)], shipped, shipped_ready)
                          for i, name in enumerate(("shipped or risk", "risk alone"))}
    for name, curve in report["tradeoff"].items():
        print("== tradeoff", name)
        for c in curve:
            print("  ", c)
    texts, report["arms"] = {}, {}
    speak = {}
    for i, n in enumerate(names):
        part = det[i * len(scenes):(i + 1) * len(scenes)]
        texts[n] = {k: v for p in part for k, v in p[0].items()}
        words = [t for p in part for t in p[1]]
        speak[n] = [r for p in part for r in p[2]]
        report["arms"][n] = {"word_saved": round(float(np.mean(words)), 3), "words": len(words),
                             "sentence_saved_incl_early_speak": m19.summary(speak[n])["saved_per_sentence"]}
    report["arms"]["risk alone"]["vs_shipped_incl_early_speak"] = m19.compare(speak["risk alone"], speak["shipped"])
    report["human_wer"] = human_wer(both, texts)
    print(json.dumps({k: report[k] for k in ("arms", "human_wer")}, indent=1))

    by = defaultdict(list)
    for r in plain:
        by[r["scene"]].append(r)
    a, b = scenes[:4], scenes[4:]
    plans = {f"{x} -> {y}": [(f, tuple(s for s in d if s not in f), tuple(e)) for f in itertools.combinations(d, 2)]
             for x, d, y, e in (("northstar", a, "youtube", b), ("youtube", b, "northstar", a))}
    plans["leave one out"] = [(f, tuple(s for s in scenes if s not in f and s != te), (te,))
                              for te in scenes for f in list(itertools.combinations([s for s in scenes if s != te], 3))[::6]]
    report["selective"] = {k: selective(by, p) for k, p in plans.items()}
    for k, v in report["selective"].items():
        print("==", k)
        for n, x in v.items():
            print("  ", n, x if len(x["rates"]) < 9 else {**x, "rates": np.quantile(x["rates"], (0, .5, .9, 1)).round(4).tolist(), "accepted": [min(x["accepted"]), max(x["accepted"])]})
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
