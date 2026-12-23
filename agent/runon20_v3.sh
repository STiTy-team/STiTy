#!/usr/bin/env bash
# Run-ons cut at 30 against 20 words on the long YouTube dev set, after the live-speed runs.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed
rm -f agent/logs/RUNON20-v3.done
until [ -f agent/logs/DPEND-all.done ]; do sleep 3; done
for w in 30 20; do agent/bench_local.sh ${P}_runon${w}_unclear25.yml configs/datasets/northstar-v3_ko+en-en_devlong.yml R$w-v3_devlong || echo "FAILED $w"; done
touch agent/logs/RUNON20-v3.done
