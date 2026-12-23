#!/usr/bin/env bash
# Held-out Korean to English again, mainline and combined candidate, to size the noise of the delay metric (numbers only).
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed D=configs/datasets/northstar-v3_ko+en-en_testlong.yml
rm -f agent/logs/REPEAT.done
agent/bench_local.sh ${P}_runon30_unclear25.yml $D T3R-U25-en || echo "FAILED base"
agent/bench_local.sh ${P}_runon30c_unclear25_dpend_try2.yml $D T3R-COMBO-en || echo "FAILED combo"
touch agent/logs/REPEAT.done
