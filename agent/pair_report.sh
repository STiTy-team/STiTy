#!/usr/bin/env bash
# usage: agent/pause_report.sh ns|all
cd "$(git rev-parse --show-toplevel)"
run_of() { ls -d agent/runs/*-"$1"-fast | tail -1; }
sets=(ns_devlong); [ "$1" = all ] && sets=(v3_devlong)
for s in "${sets[@]}"; do
  a=$(run_of ${BASE:-M3}-$s); b=$(run_of ${CAND:-UEND}-$s); echo "== $s"
  python3 -I agent/compare.py "$a" "$b" | python3 -I -c "
import json,sys
for k,v in json.load(sys.stdin)['metrics'].items():
    if '_ca_' not in k and 'fsl' not in k: print('  ',k,round(v['delta'],4),v['ci95'],v['verdict'])"
  python3 -I agent/emission_time.py "$a" "$b"
  python3 -I - "$a" "$b" <<'P'
import json,sys
A,B=[{i["id"]:[r["original"] for r in i["records"] if r["type"]=="transcribed"] for i in map(json.loads,open(p+"/items.jsonl"))} for p in sys.argv[1:3]]
for p in sys.argv[1:3]:
    m=json.load(open(p+"/summary.json"))["metrics"]; print("  ",p,{k:m.get(k) for k in("wer","comet","longyaal_ms","segments_per_item")})
n=0
for g in A:
    for k,(x,y) in enumerate((([t for t in A[g] if t not in B[g]],[t for t in B[g] if t not in A[g]]),)):
        if x or y: print("  ",g,"\n     OLD",[t[:260] for t in x][:14],"\n     NEW",[t[:260] for t in y][:14])
P
done

