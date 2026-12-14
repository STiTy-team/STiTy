#!/usr/bin/env bash
# usage: agent/ep/screen_cmp.sh BASE_V3_RUN CAND_V3_RUN
set -euo pipefail
cd "$(dirname "$0")/../.."
for R in "$1" "$2"; do uv run --project bench python -I agent/ep/rank.py "$R" --offline agent/ep/offline_v3_dev.jsonl; done
python3 -I agent/compare.py "$1" "$2" | python3 -c "
import json,sys
d=json.load(sys.stdin)
for k,v in d['metrics'].items(): print(k, v['n'], round(v['delta'],4), [round(x,4) for x in v['ci95']], v['verdict'])
print({k:v for k,v in d.get('guards',{}).items() if k in ('commit_reasons','segments_per_item','realtime_factor')})
"
