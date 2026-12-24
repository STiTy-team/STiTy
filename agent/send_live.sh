#!/usr/bin/env bash
# SURE-END live on northstar dev, twice, against the same pipeline without it (one fresh base run).
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
B=$(ls configs/pipelines/*revise_async_commit_open*_hop05a3_rehear.yml); C=$(ls configs/pipelines/*revise_async_commit_open*_hop05a3_rehear_send10.yml); D=configs/datasets/northstar_ko+en-en_devlong.yml
rm -f agent/logs/SENDL.done
until [ -f agent/logs/SEND10.done ]; do sleep 2; done
agent/bench_local.sh $C $D RT-SEND10-1 || echo "RUN FAILED 1"
agent/bench_local.sh $B $D RT-REHEAR2-1 || echo "RUN FAILED base"
agent/bench_local.sh $C $D RT-SEND10-2 || echo "RUN FAILED 2"
touch agent/logs/SENDL.done
