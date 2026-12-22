#!/usr/bin/env bash
# Real-time check of the candidate mainline on clean northstar (timing + quality), then fast pace on northstar-chaos.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise D=configs/datasets
agent/bench_local.sh ${P}_async_commit_open_gate50_loopesc.yml $D/northstar_ko+en-en_devlong.yml RT-LOOPESC-ns_devlong
STITY_BENCH_PACE=fast agent/bench_local.sh ${P}_open_gate50_loopesc.yml $D/northstar-chaos_open-en_devlong.yml LOOPESC-chaos
touch agent/logs/LOOPESC.done
