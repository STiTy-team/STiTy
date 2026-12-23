#!/usr/bin/env bash
# Korean cut, early drafting and backup request together: chaos, live northstar, then held-out v3 (numbers only).
# Merge rule, fixed before the run: held-out COMET interval above -0.02 both ways, word errors unchanged, and the average timing over
# the held-out videos that can move (agent/emission_time.py) not later than the mainline.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise D=configs/datasets
S=open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2
rm -f agent/logs/COMBO*.done
STITY_BENCH_PACE=fast agent/bench_local.sh ${P}_$S.yml $D/northstar-chaos_ko+en-en_devlong.yml COMBO-chaos || echo "FAILED chaos"
agent/bench_local.sh ${P}_async_commit_$S.yml $D/northstar_ko+en-en_devlong.yml RT-COMBO2-ns_devlong || echo "FAILED rt"
touch agent/logs/COMBO-dev.done
for l in en ko; do STITY_BENCH_PACE=fast agent/bench_local.sh ${P}_$S.yml $D/northstar-v3_ko+en-${l}_testlong.yml T3-COMBO-$l || echo "FAILED t3 $l"; done
touch agent/logs/COMBO-all.done
