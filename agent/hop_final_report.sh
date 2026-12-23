#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"
one() { ls -d agent/runs/*-"$1" | tail -1; }
python3 -I agent/rt_compare.py "$(one RT-PROV-1)" "$(one RT-PROV-2)" "$(one RT-PROV-3)" "$(one RT-HOP-1)" "$(one RT-HOP-2)"
for l in en ko; do
  a=$(one T3-PROV-$l-fast) b=$(one T3-HOP-$l-fast); echo "== held-out into $l"
  python3 -I agent/compare.py "$a" "$b" | python3 -I -c "
import json,sys
for k,v in json.load(sys.stdin)['metrics'].items():
    if '_ca_' not in k and 'fsl' not in k: print('  ',k,round(v['delta'],4),v['ci95'],v['verdict'])"
  python3 -I agent/emission_time.py "$a" "$b"
  python3 -I - "$a" "$b" <<'P'
import json,sys
for p in sys.argv[1:]:
    m=json.load(open(p+"/summary.json"))["metrics"]; print("  ",p.split("/")[-1],{k:round(m[k],4) for k in("wer","comet","longyaal_ms","segments_per_item")})
P
done
python3 -I agent/spend.py --budget-usd 5 --since 2026-12-22T15:00 | tail -1
