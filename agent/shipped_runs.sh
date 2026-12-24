#!/usr/bin/env bash
# Our side of the comparison with the shipped pipelines' saved runs (S3): live, only the scenes not measured live yet.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3.yml
rm -f agent/logs/SHIPPED.done
until [ -f agent/logs/REFACTOR.done ]; do sleep 2; done
agent/bench_local.sh $P configs/datasets/northstar_ko+en-en_testlong.yml RT-SHIP-en_testlong || echo "RUN FAILED en"
agent/bench_local.sh $P configs/datasets/northstar_ko+en-ko.yml RT-SHIP-ko_all || echo "RUN FAILED ko"
touch agent/logs/SHIPPED.done
