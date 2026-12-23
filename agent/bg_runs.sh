#!/usr/bin/env bash
# Nobody speaking, then chaos, with the stricter guest rules.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
rm -f agent/logs/BG.done
bash agent/noise_only.sh _open_gate50_loopesc_gap15_newc15_guest30_mixed > agent/logs/noise_bg.log 2>&1
STITY_BENCH_PACE=fast agent/bench_local.sh configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc15_guest30_mixed.yml configs/datasets/northstar-chaos_ko+en-en_devlong.yml BG-chaos
touch agent/logs/BG.done
