#!/usr/bin/env bash
# HEAD-START live on northstar dev, alone and with SURE-END; then SURE-END at -0.05 on the dev sets.
# Rules, fixed before the run. HEAD-START: merged if the finished lines are identical and the live delay with computing falls by 0.15 s or more.
# SURE-END -0.05: goes to held-out once if WER is not higher than without it on both dev sets and the delay still falls by 0.3 s or more.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
L=$(ls configs/pipelines/*revise_async_commit_open*_hop05a3_rehear_ahead.yml); D=configs/datasets/northstar_ko+en-en_devlong.yml
S=$(ls configs/pipelines/*reg_revise_open*_hop05a3_rehear_send05.yml)
rm -f agent/logs/AHEAD.live agent/logs/AHEAD.done
agent/bench_local.sh $L $D RT-AHEAD-1 || echo "RUN FAILED ahead"
agent/bench_local.sh ${L/_ahead/_send10_ahead} $D RT-SEND10AHEAD-1 || echo "RUN FAILED both"
touch agent/logs/AHEAD.live
STITY_BENCH_PACE=fast agent/bench_local.sh $S $D SEND05-ns_devlong || echo "RUN FAILED ns"
STITY_BENCH_PACE=fast agent/bench_local.sh $S configs/datasets/northstar-v3_ko+en-en_devlong.yml SEND05-v3_devlong || echo "RUN FAILED v3"
touch agent/logs/AHEAD.done
