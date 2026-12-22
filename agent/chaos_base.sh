#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"; export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
until grep -q '^== LSPLIT ' agent/logs/lsplit.log; do sleep 1; done
tmux kill-session -t lsplit; sleep 4
STITY_BENCH_PACE=fast agent/bench_local.sh configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise.yml configs/datasets/northstar-chaos_ko+en-en_devlong.yml CHAOS-BASE
touch agent/logs/CHAOS_BASE.done
