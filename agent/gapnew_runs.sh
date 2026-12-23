#!/usr/bin/env bash
# Skipped-speech recovery + newcomer rule: chaos with only ko+en declared (fast pace), then clean northstar at live speed.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise D=configs/datasets
rm -f agent/logs/GAPNEW.done
STITY_BENCH_PACE=fast agent/bench_local.sh ${P}_open_gate50_loopesc_gap15_newc25.yml $D/northstar-chaos_ko+en-en_devlong.yml GAPNEW-chaos
cp /tmp/cohere-worker.log agent/logs/gapnew_chaos_worker.log
agent/bench_local.sh ${P}_async_commit_open_gate50_loopesc_gap15_newc25.yml $D/northstar_ko+en-en_devlong.yml RT-GAPNEW-ns_devlong
cp /tmp/cohere-worker.log agent/logs/gapnew_ns_worker.log
touch agent/logs/GAPNEW.done
