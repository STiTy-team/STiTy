#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
export STITY_BENCH_PACE=fast
until [ -f agent/ep/confirm.done ]; do sleep 30; done
C=configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0.yml
for d in en_test en_testlong ko_test ko_testlong; do
  agent/bench_local.sh $C configs/datasets/northstar-v3_ko+en-$d.yml "AS-EP-T3-ep0-$d" > agent/ep/t3-$d.out 2>&1
  echo "$d rc=$? $(tail -1 agent/ep/t3-$d.out)" >> agent/ep/t3.list
done
echo done > agent/ep/t3.done
