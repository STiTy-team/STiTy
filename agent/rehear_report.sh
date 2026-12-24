#!/usr/bin/env bash
# Held-out numbers for REHEAR2, never text.
cd "$(git rev-parse --show-toplevel)"; S=agent/s3
one() { ls -d agent/runs/*-"$1" | tail -1; }
echo "failures $(grep -c 'RUN FAILED\|TRANS-ERROR\|ASR-RECOVER' agent/logs/rehear2_heldout.log), taken $(grep -c 'ASR-REHEAR took' agent/logs/rehear2_heldout.log), kept $(grep -c 'ASR-REHEAR kept' agent/logs/rehear2_heldout.log)"
N=$(one RT-REHEAR2-en_testlong); V=$(one REHEAR2-v3_testlong-fast); EN=$(ls -d $S/asr.qwen-seg-koen+mt.qwen3.5-4b__northstar_ko+en-en*)
uv run --project bench python agent/empty_lab.py $N | grep -o "^scene[0-9] sentences [0-9]* empty \[[^]]*\]"
uv run --project bench python agent/rescore.py $EN agent/logs/rescore_rehear2 shipped=$EN vela=$(ls -d $S/vela@v2__*_en_longform*) before=$(one RT-SHIP-en_testlong) after=$N 2>&1 | grep "held-out\|after\|Error"
echo "larger held-out set"; python3 -I agent/same_lines.py agent/runs/1224-131034-T3-HOP-en-fast "$V" | head -1
python3 -I agent/compare.py agent/runs/1224-131034-T3-HOP-en-fast "$V" | python3 -I -c "
import json,sys
for k,v in json.load(sys.stdin)['metrics'].items():
    if k in('comet','wer','longyaal_ms'): print(k,round(v['delta'],4),v['ci95'],v['verdict'])"
python3 -I agent/spend.py --budget-usd 5 --since 2026-12-22T15:00 | tail -1
