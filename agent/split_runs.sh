#!/usr/bin/env bash
# Early drafting and the backup request on held-out v3 (numbers only), then the refined Korean cut on the long dev set.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed D=configs/datasets/northstar-v3_ko+en
rm -f agent/logs/SPLIT*.done
for l in en ko; do agent/bench_local.sh ${P}_runon30_unclear25_dpend_try2.yml $D-${l}_testlong.yml T3-DPTRY-$l || echo "FAILED t3 $l"; done
touch agent/logs/SPLIT-t3.done
agent/bench_local.sh ${P}_runon30c_unclear25.yml $D-en_devlong.yml CONN2-v3_devlong || echo "FAILED conn2"
touch agent/logs/SPLIT-all.done
