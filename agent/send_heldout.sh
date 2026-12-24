#!/usr/bin/env bash
# SURE-END on held-out northstar-v3, both directions, numbers only. Rule, fixed before the run: merged if the delay falls in both directions
# and neither WER nor COMET is clearly worse in either.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=$(ls configs/pipelines/*reg_revise_open*_hop05a3_rehear_send10.yml)
rm -f agent/logs/SENDH.done
until [ -f agent/logs/SENDL.done ]; do sleep 2; done
agent/bench_local.sh $P configs/datasets/northstar-v3_ko+en-en_testlong.yml T3-SEND10-en || echo "RUN FAILED en"
agent/bench_local.sh $P configs/datasets/northstar-v3_ko+en-ko_testlong.yml T3-SEND10-ko || echo "RUN FAILED ko"
touch agent/logs/SENDH.done
