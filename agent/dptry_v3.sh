#!/usr/bin/env bash
# Early drafting and the backup request on the long dev set, to read the lines that come out later.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
rm -f agent/logs/DPTRY-v3.done
until [ -f agent/logs/SPLIT-all.done ]; do sleep 3; done
agent/bench_local.sh configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed_runon30_unclear25_dpend_try2.yml configs/datasets/northstar-v3_ko+en-en_devlong.yml DPTRY-v3_devlong || echo "FAILED dptry"
touch agent/logs/DPTRY-v3.done
