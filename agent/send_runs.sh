#!/usr/bin/env bash
# SURE-END: a finished sentence is confirmed on its second matching hearing when speech went on and the recognizer is sure.
# Rule, fixed before the run (dev only): goes on to live and held-out checks if northstar delay falls by 0.3 s or more, neither WER nor COMET
# is clearly worse on northstar or the long dev set, and no more invented lines are spoken as sure on chaos.
# usage: bash agent/send_runs.sh SUFFIX TAG
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=$(ls configs/pipelines/*reg_revise_open*_hop05a3_rehear_$1.yml)
rm -f agent/logs/$2.done agent/logs/$2.short
agent/bench_local.sh $P configs/datasets/northstar_ko+en-en_devlong.yml $2-ns_devlong || echo "RUN FAILED ns"
agent/bench_local.sh $P configs/datasets/northstar-chaos_ko+en-en_devlong.yml $2-chaos || echo "RUN FAILED chaos"
touch agent/logs/$2.short
agent/bench_local.sh $P configs/datasets/northstar-v3_ko+en-en_devlong.yml $2-v3_devlong || echo "RUN FAILED v3"
touch agent/logs/$2.done
