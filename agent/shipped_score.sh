#!/usr/bin/env bash
# Everyone on the same answer key. usage: bash agent/shipped_score.sh r2|r1
cd "$(git rev-parse --show-toplevel)"
S=agent/s3; EN=$(ls -d $S/asr.qwen-seg-koen+mt.qwen3.5-4b__northstar_ko+en-en*); KO=$(ls -d agent/runs/*-RT-SHIP-ko_all | tail -1); T=$(ls -d agent/runs/*-RT-SHIP-en_testlong | tail -1)
[ "$1" = r2 ] && KEY=$EN || KEY=$KO
uv run --project bench python agent/rescore.py "$KEY" agent/logs/rescore_$1 shipped-en=$EN vela-en=$(ls -d $S/vela@v2__*_en_longform*) ours-en=agent/runs/1224-012626-RT-HOP-1,$T \
  shipped-ko=$(ls -d $S/asr.qwen-seg-koen+mt.qwen3.5-4b__northstar_ko+en-ko*) vela-ko=$(ls -d $S/vela@v2__*en-ko*) cutboth-ko=$(ls -d $S/common*cut-both*) finish-ko=$(ls -d $S/common*finish__*) ours-ko=$KO 2>&1 | grep "^en |\|^ko |\|^COMET\|Error"
