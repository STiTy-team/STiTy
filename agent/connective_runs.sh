#!/usr/bin/env bash
# Cuts at Korean connectives on the long dev set, then with early drafting and the backup request: live northstar, held-out v3 (numbers only).
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise S=open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25 D=configs/datasets
rm -f agent/logs/CONN*.done
STITY_BENCH_PACE=fast agent/bench_local.sh ${P}_$S.yml $D/northstar-v3_ko+en-en_devlong.yml CONN-v3_devlong || echo "FAILED dev"
touch agent/logs/CONN-dev.done
agent/bench_local.sh ${P}_async_commit_${S}_dpend_try2.yml $D/northstar_ko+en-en_devlong.yml RT-COMBO-ns_devlong || echo "FAILED rt"
touch agent/logs/CONN-rt.done
for l in en ko; do STITY_BENCH_PACE=fast agent/bench_local.sh ${P}_${S}_dpend_try2.yml $D/northstar-v3_ko+en-${l}_testlong.yml T3-COMBO-$l || echo "FAILED t3 $l"; done
touch agent/logs/CONN-all.done
