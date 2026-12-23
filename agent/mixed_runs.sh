#!/usr/bin/env bash
# Candidate and mainline back to back at live speed (delay needs both), then the candidate on chaos.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise D=configs/datasets
rm -f agent/logs/MIXED*.done
agent/bench_local.sh ${P}_async_commit_open_gate50_loopesc_gap15_newc25_mixed.yml $D/northstar_ko+en-en_devlong.yml RT-MIXED-ns_devlong
agent/bench_local.sh ${P}_async_commit_open_gate50_loopesc.yml $D/northstar_ko+en-en_devlong.yml RT-LOOPESC2-ns_devlong
touch agent/logs/MIXED_RT.done
STITY_BENCH_PACE=fast agent/bench_local.sh ${P}_open_gate50_loopesc_gap15_newc25_mixed.yml $D/northstar-chaos_ko+en-en_devlong.yml MIXED-chaos
touch agent/logs/MIXED.done
