#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"
one() { ls -d agent/runs/*-"$1" | tail -1; }
runs=("$(one RT-M4-1)" "$(one RT-M4-2)" "$(one RT-PROV-1)" "$(one RT-PROV-2)")
python3 -I agent/rt_compare.py "${runs[@]}"
python3 -I - "${runs[@]}" <<'P'
import json,sys
for p in sys.argv[1:]:
    m=json.load(open(p+"/summary.json"))["metrics"]; print(p.split("/")[-1],{k:round(m[k],4) for k in("wer","comet","longyaal_ms","longyaal_ca_ms") if m.get(k) is not None})
P
echo "== v3_devlong: mainline -> steady provider"
a=$(one UEND-v3_devlong-fast) b=$(one PROV-v3_devlong-fast)
python3 -I agent/compare.py "$a" "$b" | python3 -I -c "
import json,sys
for k,v in json.load(sys.stdin)['metrics'].items():
    if '_ca_' not in k and 'fsl' not in k: print('  ',k,round(v['delta'],4),v['ci95'],v['verdict'])"
python3 -I agent/emission_time.py "$a" "$b"
echo "== providers that answered, since the first run"
python3 -I - <<'P'
import json,glob,os,collections
c=collections.Counter(); usd=collections.Counter()
for l in open(max(glob.glob("translation_usage.jsonl"),key=os.path.getmtime)):
    d=json.loads(l)
    if d.get("provider"): c[d["provider"]]+=1; usd[d["provider"]]+=d["cost"]
for k,n in c.most_common(12): print("  ",k,n,"usd per 1000 calls",round(1000*usd[k]/n,4))
P
python3 -I agent/spend.py --budget-usd 5 --since 2026-12-22T15:00 | tail -1
