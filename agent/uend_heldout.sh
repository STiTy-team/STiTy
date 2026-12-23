#!/usr/bin/env bash
# Held-out Korean to English for the unmarked-sentence cut (numbers only).
# Merge rule, fixed before the run: against each of the two saved mainline runs, word errors unchanged and
# the COMET interval above -0.02. Delay is reported but not part of the rule: it moves 0.4 s between repeats here.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
rm -f agent/logs/UENDT3.done
agent/bench_local.sh configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend.yml configs/datasets/northstar-v3_ko+en-en_testlong.yml T3-UEND-en || echo "RUN FAILED"
touch agent/logs/UENDT3.done
