#!/usr/bin/env bash
# Full pipeline, open languages + confidence gate against the mainline, on clean northstar and on northstar-chaos (quality only, fast pace).
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise D=configs/datasets
agent/bench_local.sh ${P}_open_gate.yml $D/northstar_ko+en-en_devlong.yml GATE-ns_devlong
agent/bench_local.sh $P.yml $D/northstar_ko+en-en_devlong.yml GATEBASE-ns_devlong
agent/bench_local.sh ${P}_open_gate.yml $D/northstar-chaos_open-en_devlong.yml GATE-chaos
agent/bench_local.sh $P.yml $D/northstar-chaos_ko+en-en_devlong.yml GATEBASE-chaos
touch agent/logs/GATE.done
