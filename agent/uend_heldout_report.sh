#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"
run_of() { ls -d agent/runs/*-"$1"-en-fast | tail -1; }
c=$(run_of T3-UEND)
for b in T3-COMBO T3R-COMBO; do
  echo "== $b -> T3-UEND"
  python3 -I agent/compare.py "$(run_of $b)" "$c" | python3 -I -c "
import json,sys
for k,v in json.load(sys.stdin)['metrics'].items():
    if '_ca_' not in k and 'fsl' not in k: print('  ',k,round(v['delta'],4),v['ci95'],v['verdict'])"
  python3 -I agent/emission_time.py "$(run_of $b)" "$c"
done
python3 -I - "$(run_of T3-COMBO)" "$(run_of T3R-COMBO)" "$c" <<'P'
import json,sys
for p in sys.argv[1:]:
    m=json.load(open(p+"/summary.json"))["metrics"]
    n=sum(r["type"]=="transcribed" for l in open(p+"/items.jsonl") for r in json.loads(l)["records"])
    print(p.split("/")[-1],{k:round(m[k],4) for k in("wer","comet","longyaal_ms")},"lines",n)
P
python3 -I agent/spend.py --budget-usd 5 --since 2026-12-22T15:00 | tail -1
