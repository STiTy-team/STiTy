#!/usr/bin/env bash
# Final gates for the unclear-line candidate: live-speed northstar (delay), then held-out v3 (numbers only).
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise S=open_gate50_loopesc_gap15_newc25_mixed_runon30_unclear25 D=configs/datasets
rm -f agent/logs/U25-*.done
agent/bench_local.sh ${P}_async_commit_$S.yml $D/northstar_ko+en-en_devlong.yml RT-U25-ns_devlong || echo "FAILED rt"
touch agent/logs/U25-rt.done
for l in en ko; do
  STITY_BENCH_PACE=fast agent/bench_local.sh ${P}_$S.yml $D/northstar-v3_ko+en-${l}_testlong.yml T3-U25-$l || echo "FAILED t3 $l"
done
touch agent/logs/U25-all.done
