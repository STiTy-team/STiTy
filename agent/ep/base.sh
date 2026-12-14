#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
export STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0.yml
for d in northstar_ko+en-en_dev30 northstar_ko+en-en_dev northstar_ko+en-en_devlong northstar-v3_ko+en-en_dev northstar-v3_ko+en-en_devlong; do
  agent/bench_local.sh $P configs/datasets/$d.yml "EP-base-$d" > agent/ep/base-$d.out 2>&1
  echo "$d rc=$? $(tail -1 agent/ep/base-$d.out)" >> agent/ep/base.list
done
echo done > agent/ep/base.done
