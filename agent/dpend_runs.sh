#!/usr/bin/env bash
# Early translation from words heard once against a repeat of the mainline, both at live speed on the original northstar.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30_unclear25 D=configs/datasets
rm -f agent/logs/DPEND*.done
until [ -f agent/logs/RUNON20-all.done ]; do sleep 3; done
agent/bench_local.sh ${P}_dpend.yml $D/northstar_ko+en-en_devlong.yml RT-DPEND-ns_devlong || echo "FAILED dpend"
touch agent/logs/DPEND-ns.done
agent/bench_local.sh $P.yml $D/northstar_ko+en-en_devlong.yml RT-U25b-ns_devlong || echo "FAILED base repeat"
touch agent/logs/DPEND-all.done
