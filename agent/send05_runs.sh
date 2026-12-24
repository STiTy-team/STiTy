#!/usr/bin/env bash
# SURE-END at -0.05 with HEAD-START: live and noise on dev, then held-out once, numbers only.
# Rule, fixed before the run: merged if held-out delay falls in both directions, neither WER nor COMET is clearly worse in either,
# and no more invented lines are spoken as sure on chaos.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
L=$(ls configs/pipelines/*revise_async_commit_open*_rehear_send05_ahead.yml); F=$(ls configs/pipelines/*reg_revise_open*_rehear_send05_ahead.yml); D=configs/datasets
rm -f agent/logs/S05.dev agent/logs/S05.done
agent/bench_local.sh $L $D/northstar_ko+en-en_devlong.yml RT-S05A-1 || echo "RUN FAILED live"
export STITY_BENCH_PACE=fast
agent/bench_local.sh $F $D/northstar-chaos_ko+en-en_devlong.yml S05A-chaos || echo "RUN FAILED chaos"
touch agent/logs/S05.dev
agent/bench_local.sh $F $D/northstar-v3_ko+en-en_testlong.yml T3-S05A-en || echo "RUN FAILED en"
agent/bench_local.sh $F $D/northstar-v3_ko+en-ko_testlong.yml T3-S05A-ko || echo "RUN FAILED ko"
touch agent/logs/S05.done
