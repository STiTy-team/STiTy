#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
B=configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0.yml
C=configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0.yml
run() { agent/bench_local.sh $1 configs/datasets/$2.yml "$3" > agent/ep/confirm-$3.out 2>&1; echo "$3 rc=$? $(tail -1 agent/ep/confirm-$3.out)" >> agent/ep/confirm.list; }
export STITY_BENCH_PACE=fast
for d in northstar_ko+en-en_dev northstar_ko+en-en_devlong northstar-v3_ko+en-en_devlong; do run $C $d AS-EP-ep0-$d; done
for d in northstar_ko+en-ko_dev northstar-v3_ko+en-ko_dev; do run $B $d AS-EP-base-$d; run $C $d AS-EP-ep0-$d; done
unset STITY_BENCH_PACE
for d in northstar_ko+en-en_dev30 northstar-v3_ko+en-en_devlong2; do
  uptime >> agent/ep/confirm.list
  run $B $d AS-EP-base-$d-rt; run $C $d AS-EP-ep0-$d-rt
done
echo done > agent/ep/confirm.done
