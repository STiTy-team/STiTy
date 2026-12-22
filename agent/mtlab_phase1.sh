#!/usr/bin/env bash
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
R=agent/runs
declare -A T=([1222-032059-DSREV-PFX-v3_devlong-fast]=en [1222-035518-DSREV-PFX-v3_ko_devlong-fast]=ko [1222-094346-DSREV-PFX-ns_dev-fast]=en [1222-094831-DSREV-PFX-ns_kodev-fast]=ko)
for run in "${!T[@]}"; do
  tr() { uv run --project bench python agent/mt_lab.py translate --run $R/$run --target ${T[$run]} "$@" 2>&1 | grep -E '^\{|Error|error|budget' | tail -3; }
  mkdir -p agent/mtlab/live/$run; cp $R/$run/comet_inputs.jsonl $R/$run/comet_scores.jsonl agent/mtlab/live/$run/
  tr --source asr --name asr-base
  tr --source ref --name ref-base
done
uv run --project bench/metrics/comet python agent/mt_lab.py score agent/mtlab/*/* 2>&1 | grep n=
