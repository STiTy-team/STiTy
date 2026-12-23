#!/usr/bin/env bash
# Held-out check (numbers only): the pipeline before open languages against the candidate, both directions, fast pace.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise D=configs/datasets/northstar-v3_ko+en
rm -f agent/logs/T3.done
until [ -f agent/logs/MIXED.done ]; do sleep 5; done
for target in en ko; do
  agent/bench_local.sh $P.yml $D-${target}_testlong.yml T3-OLD-$target > /dev/null 2>&1 || echo "FAILED OLD $target"
  agent/bench_local.sh ${P}_open_gate50_loopesc_gap15_newc25_mixed.yml $D-${target}_testlong.yml T3-NEW-$target > /dev/null 2>&1 || echo "FAILED NEW $target"
done
touch agent/logs/T3.done
