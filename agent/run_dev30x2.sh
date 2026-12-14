#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b.yml
D=configs/datasets/northstar_ko+en-en_dev30.yml
for tag in B0-P-dev30-en B0-P-dev30-en-r2; do
  s=$(date +%s)
  agent/bench_local.sh $P $D $tag
  rc=$?
  cp /tmp/cohere-worker.log agent/logs/${tag}.worker.log 2>/dev/null
  echo "$tag rc=$rc wall_sec=$(( $(date +%s) - s ))" >> agent/logs/dev30x2.walls
done
echo done > agent/logs/dev30x2.done
