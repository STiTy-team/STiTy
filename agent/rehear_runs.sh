#!/usr/bin/env bash
# REHEAR: a line in a foreign language that is unsure, or short and the first of its language, is heard again in the conversation's own languages.
# Rule, fixed before the run (dev only): kept if the changed lines on both sets are more often right than before and no invented line becomes spoken as sure.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear.yml
rm -f agent/logs/REHEAR.done
agent/bench_local.sh $P configs/datasets/northstar_ko+en-en_devlong.yml REHEAR2-ns_devlong || echo "RUN FAILED ns"
agent/bench_local.sh $P configs/datasets/northstar-chaos_ko+en-en_devlong.yml REHEAR2-chaos || echo "RUN FAILED chaos"
touch agent/logs/REHEAR.done
