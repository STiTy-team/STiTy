#!/usr/bin/env bash
# Fallbacks and simplification: the finished lines must be exactly those of the runs before the change.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3.yml
rm -f agent/logs/REFACTOR.done
agent/bench_local.sh $P configs/datasets/northstar_ko+en-en_devlong.yml SAFE-ns_devlong || echo "RUN FAILED ns"
agent/bench_local.sh $P configs/datasets/northstar-chaos_ko+en-en_devlong.yml SAFE-chaos || echo "RUN FAILED chaos"
touch agent/logs/REFACTOR.done
