"""Does a cheap proxy model stack tell the same story as the final stack for one change?

usage: python -I agent/transfer_check.py PROXY_COMPARE.json FINAL_COMPARE.json [--metrics comet,laal_ca_ms]
Each input is compare.py --json output for the same baseline->candidate change on the same small slice,
once with proxy models (e.g. Cohere Nano + Hy-MT2-1.8B) and once with final models.
Verdict "proxy-ok" only if, for every metric: same sign of delta, and |proxy| / |final| within [0.5, 2],
or both deltas are inside their CIs around 0. Anything else: "use-final-models".
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("proxy", type=Path)
ap.add_argument("final", type=Path)
ap.add_argument("--metrics", default="comet,laal_ca_ms,wer")
args = ap.parse_args()
p, f = json.loads(args.proxy.read_text())["metrics"], json.loads(args.final.read_text())["metrics"]
rows, ok = {}, True
for m in args.metrics.split(","):
    if m not in p and m not in f:
        rows[m] = "not measured in either run (skipped)"
        continue
    if m not in p or m not in f:
        rows[m] = "measured in one run only"
        ok = False
        continue
    dp, df = p[m]["delta"], f[m]["delta"]
    both_null = p[m]["verdict"] == f[m]["verdict"] == "no-difference"
    same_sign = (dp > 0) == (df > 0)
    ratio = abs(dp) / abs(df) if df else float("inf")
    agree = both_null or (same_sign and 0.5 <= ratio <= 2 and p[m]["verdict"] == f[m]["verdict"])
    rows[m] = {"proxy": dp, "final": df, "ratio": ratio, "verdicts": [p[m]["verdict"], f[m]["verdict"]],
               "agree": agree}
    ok &= agree
print(json.dumps({"verdict": "proxy-ok" if ok else "use-final-models", "metrics": rows}, indent=2))
