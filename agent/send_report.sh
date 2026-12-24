#!/usr/bin/env bash
# usage: bash agent/send_report.sh TAG SET BASE_RUN  (dev sets only)
cd "$(git rev-parse --show-toplevel)"; C=$(ls -d agent/runs/*-$1-$2-fast | tail -1); B=$3
echo "== $2: $B -> $C"
python3 -I agent/compare.py "$B" "$C" | python3 -I -c "
import json,sys
for k,v in json.load(sys.stdin)['metrics'].items():
    if k in('comet','wer','cer','longyaal_ms','segments_per_item'): print('  ',k,*(round(v[x],4) for x in('base','cand') if x in v),round(v['delta'],4),v['ci95'],v['verdict'])"
python3 -I -c "
import json,sys
a,b=(json.load(open(p+'/summary.json'))['metrics'] for p in sys.argv[1:])
print('   delay',round(a['longyaal_ms']),'->',round(b['longyaal_ms']),'| wer',round(a['wer'],4),round(b['wer'],4),'| comet',round(a['comet'],4),round(b['comet'],4),'| lines per item',a['segments_per_item'],b['segments_per_item'])" "$B" "$C"
