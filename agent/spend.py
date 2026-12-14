"""API spend so far, from the usage lines the `api` translator appends (translation_usage.jsonl).

usage: python -I agent/spend.py [--usage translation_usage.jsonl] [--budget-usd 20] [--since 2026-12-14]
Exit code 3 when the budget is used up, so a loop can stop on it.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--usage", type=Path, default=Path("translation_usage.jsonl"))
ap.add_argument("--budget-usd", type=float, required=True)
ap.add_argument("--since", help="ISO date; count only calls after it")
args = ap.parse_args()

since = datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc).timestamp() if args.since else 0
calls = cost = tokens_in = tokens_out = unpriced = 0
if args.usage.exists():
    for line in args.usage.read_text().splitlines():
        u = json.loads(line)
        if u.get("t", 0) < since:
            continue
        calls += 1
        cost += float(u.get("cost") or 0)
        unpriced += not u.get("cost")
        tokens_in += u.get("in") or 0
        tokens_out += u.get("out") or 0
report = {"calls": calls, "cost_usd": round(cost, 4), "budget_usd": args.budget_usd,
          "left_usd": round(args.budget_usd - cost, 4), "tokens_in": tokens_in,
          "tokens_out": tokens_out, "calls_without_price": unpriced}
print(json.dumps(report))
if unpriced:
    print("WARNING: some calls carry no price; estimate them from tokens x the provider's price "
          "list before trusting left_usd", file=sys.stderr)
sys.exit(3 if cost >= args.budget_usd else 0)
