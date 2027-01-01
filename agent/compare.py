"""Paired comparison of two bench runs of the SAME dataset config.

usage: python -I agent/compare.py BASE_RUN_DIR CAND_RUN_DIR [--json out.json] [--resamples 1000]
"""
import argparse
import json
import random
import sys
from pathlib import Path

LOWER_IS_BETTER = {"wer", "cer", "laal_ms", "laal_ca_ms", "yaal_ms", "yaal_ca_ms",
                   "avg_fsl_sec", "token_emission_ms", "token_emission_ca_ms"}
ITEM_METRICS = ["wer", "cer", "sentence_bleu", "laal_ms", "laal_ca_ms", "yaal_ms",
                "yaal_ca_ms", "avg_fsl_sec", "token_emission_ms", "token_emission_ca_ms"]


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summary(run: Path) -> dict:
    return json.loads((run / "summary.json").read_text())


def same_data(a: dict, b: dict) -> None:
    da, db = a["identity"]["dataset"], b["identity"]["dataset"]
    if (da["ref"], da["hash"]) != (db["ref"], db["hash"]):
        sys.exit(f"different dataset configs: {da['ref']}@{da['hash']} vs {db['ref']}@{db['hash']}")


def bootstrap(diffs: list[float], resamples: int, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return sum(diffs) / n, means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def item_pairs(base: Path, cand: Path, metric: str) -> list[tuple[float, float]]:
    a = {r["id"]: r for r in jsonl(base / "items.jsonl") if r.get("status") == "ok"}
    b = {r["id"]: r for r in jsonl(cand / "items.jsonl") if r.get("status") == "ok"}
    return [(a[i][metric], b[i][metric]) for i in a.keys() & b.keys()
            if a[i].get(metric) is not None and b[i].get(metric) is not None]


def comet_pairs(base: Path, cand: Path) -> list[tuple[float, float]]:
    ia, ib = jsonl(base / "comet_inputs.jsonl"), jsonl(cand / "comet_inputs.jsonl")
    sa, sb = jsonl(base / "comet_scores.jsonl"), jsonl(cand / "comet_scores.jsonl")
    ia, ib = ([s for s in x if s["src"].strip()] for x in (ia, ib))
    if len(ia) != len(sa) or len(ib) != len(sb) or not (ia and ib):
        return []
    key = lambda s: (s["pair"], s["src"], s["ref"])  # noqa: E731
    if [key(s) for s in ia] != [key(s) for s in ib]:
        sys.exit("comet_inputs differ in (pair, src, ref): the runs did not score the same sentences")
    return [(x["comet"], y["comet"]) for x, y in zip(sa, sb)]


SMALLEST_RELEVANT = {"avg_fsl_sec": 0.020, "token_emission_ms": 20, "token_emission_ca_ms": 20,
                     "laal_ms": 20, "laal_ca_ms": 20, "yaal_ms": 20, "yaal_ca_ms": 20}


def call(lo: float, hi: float, metric: str) -> str:
    """Better or worse only when the whole interval lies beyond what a clock can wobble."""
    sign, band = (-1 if metric in LOWER_IS_BETTER else 1), SMALLEST_RELEVANT.get(metric, 0.0)
    worst, best = sorted((sign * lo, sign * hi))
    return "better" if worst > band else "worse" if best < -band else "no-difference"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("cand", type=Path)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    sa, sb = summary(args.base), summary(args.cand)
    same_data(sa, sb)
    out = {"base": str(args.base), "cand": str(args.cand), "metrics": {}, "guards": {}}
    for metric in ["comet", *ITEM_METRICS]:
        pairs = comet_pairs(args.base, args.cand) if metric == "comet" else item_pairs(args.base, args.cand, metric)
        if len(pairs) < 2:
            if metric == "comet":
                out["metrics"][metric] = {"n": len(pairs), "verdict": "NOT COMPARED: scores are missing or do not fit the inputs"}
            continue
        mean, lo, hi = bootstrap([b - a for a, b in pairs], args.resamples)
        verdict = call(lo, hi, metric)
        out["metrics"][metric] = {"n": len(pairs), "delta": mean, "ci95": [lo, hi], "verdict": verdict}
    for key in ("empty_transcription_output", "errored", "items", "realtime_factor"):
        out["guards"][key] = [sa["counts"].get(key), sb["counts"].get(key)]
    for key in ("commit_reasons", "lang_detect_accuracy", "segments_per_item", "gpu_other_peak_mib"):
        out["guards"][key] = [sa["metrics"].get(key), sb["metrics"].get(key)]
    out["guards"]["code_commit"] = [(sa.get("source") or {}).get("commit"), (sb.get("source") or {}).get("commit")]
    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        args.json.write_text(text)


if __name__ == "__main__":
    main()
