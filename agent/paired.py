"""Paired bootstrap for any per-unit number the bench does not score itself (failure counts per scene,
EVS per item, hallucinated words per minute per video, ...).

usage: python -I agent/paired.py BASE.json CAND.json --lower-is-better [--name hallucinated_wpm] [--json OUT]
BASE.json / CAND.json: {"<unit id>": number, ...} over the same units (scenes, videos or items), as your
tagger or metric script writes them. Units present in only one file are an error: fix the inputs.
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("base", type=Path)
ap.add_argument("cand", type=Path)
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--lower-is-better", action="store_true")
g.add_argument("--higher-is-better", action="store_true")
ap.add_argument("--name", default="value")
ap.add_argument("--resamples", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--json", type=Path)
args = ap.parse_args()
base, cand = json.loads(args.base.read_text()), json.loads(args.cand.read_text())
if set(base) != set(cand):
    sys.exit(f"units differ: only in base {sorted(set(base) - set(cand))[:5]}, only in cand {sorted(set(cand) - set(base))[:5]}")
keys = sorted(base)
diffs = [cand[k] - base[k] for k in keys]
rng = random.Random(args.seed)
boots = sorted(statistics.fmean(rng.choice(diffs) for _ in diffs) for _ in range(args.resamples))
lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
good = -1 if args.lower_is_better else 1
verdict = "better" if (lo > 0 if good > 0 else hi < 0) else "worse" if (hi < 0 if good > 0 else lo > 0) else "no-difference"
out = {"metric": args.name, "units": len(keys), "base_mean": round(statistics.fmean(base.values()), 4),
       "cand_mean": round(statistics.fmean(cand.values()), 4), "delta": round(statistics.fmean(diffs), 4),
       "ci95": [round(lo, 4), round(hi, 4)], "verdict": verdict,
       "direction": "lower is better" if args.lower_is_better else "higher is better"}
print(json.dumps(out, ensure_ascii=False))
if args.json:
    args.json.write_text(json.dumps(out, ensure_ascii=False, indent=1))
