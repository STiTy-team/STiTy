#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"
run_of() { ls -d agent/runs/*-"$1"-fast | tail -1; }
for pair in "T3-COMBO-en T3-PROV-en" "T3R-COMBO-en T3-PROV-en" "T3-UEND-en T3-PROV-en" "T3-COMBO-ko T3-PROV-ko"; do
  set -- $pair; echo "== $1 -> $2"
  python3 -I agent/compare.py "$(run_of $1)" "$(run_of $2)" | python3 -I -c "
import json,sys
for k,v in json.load(sys.stdin)['metrics'].items():
    if k in('comet','wer','cer','sentence_bleu'): print('  ',k,round(v['delta'],4),v['ci95'],v['verdict'])"
  python3 -I agent/emission_time.py "$(run_of $1)" "$(run_of $2)"
done
python3 -I agent/spend.py --budget-usd 5 --since 2026-12-22T15:00 | tail -1
