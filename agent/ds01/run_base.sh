#!/usr/bin/env bash
# DS-01: mainline on northstar-v3 dev items and dev longform, fast pacing.
cd /home/hyoungjoojin/Desktop/skkai/STiTy
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0.yml
bash agent/bench_local.sh $P configs/datasets/northstar-v3_ko+en-en_dev.yml DS-01-base-v3dev > agent/ds01/run_dev.out 2>&1
bash agent/bench_local.sh $P configs/datasets/northstar-v3_ko+en-en_devlong.yml DS-01-base-v3devlong > agent/ds01/run_devlong.out 2>&1
touch agent/ds01/run_base.done
