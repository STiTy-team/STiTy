#!/usr/bin/env bash
# Held-out check of REHEAR, numbers only: northstar scenes 3-4 to English, live, and northstar-v3 to English, fast.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
rm -f agent/logs/REHEARH.done
agent/bench_local.sh $(ls configs/pipelines/*revise_async_commit_open*_hop05a3_rehear.yml) configs/datasets/northstar_ko+en-en_testlong.yml RT-REHEAR2-en_testlong || echo "RUN FAILED ns"
STITY_BENCH_PACE=fast agent/bench_local.sh $(ls configs/pipelines/*reg_revise_open*_hop05a3_rehear.yml) configs/datasets/northstar-v3_ko+en-en_testlong.yml REHEAR2-v3_testlong || echo "RUN FAILED v3"
touch agent/logs/REHEARH.done
