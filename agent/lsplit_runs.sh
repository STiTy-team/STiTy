#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"; export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
B=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_lsplit
for v in "" _pend; do agent/bench_local.sh $B$v.yml configs/datasets/northstar_ko+en-en_devlong.yml RT-LSPLIT$v-ns_devlong; echo "== LSPLIT$v $(date +%T)"; done
touch agent/logs/LSPLIT.done
