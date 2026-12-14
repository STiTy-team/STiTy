#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
export STITY_BENCH_PACE=fast
until [ -f agent/ep/offline.done ]; do sleep 20; done
for ep in 0 10 08 15; do
  P=configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep$ep.yml
  for d in northstar_ko+en-en_dev30 northstar-v3_ko+en-en_dev; do
    agent/bench_local.sh $P configs/datasets/$d.yml "AS-EP-ep$ep-$d" > agent/ep/screen-ep$ep-$d.out 2>&1
    echo "ep$ep $d rc=$? $(tail -1 agent/ep/screen-ep$ep-$d.out)" >> agent/ep/screen.list
  done
done
echo done > agent/ep/screen.done
