#!/usr/bin/env bash
# Cut at Korean sentence ends without a period. Kept if delay falls on the video that has them, word errors stay, and every new cut reads well.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
rm -f agent/logs/UEND.done
agent/bench_local.sh configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend.yml configs/datasets/northstar-v3_ko+en-en_devlong.yml UEND-v3_devlong || echo "FAILED v3"
touch agent/logs/UEND.done
