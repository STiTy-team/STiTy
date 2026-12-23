#!/usr/bin/env bash
# Decode every 0.5 s with three matching decodes (same 1 s of evidence) against every 1 s with two.
# Screening rule, fixed before the runs: go on to live runs only if the audio-clock delay (longyaal_ms) falls by 100 ms or more
# on both sets and word errors are not worse on either (compare.py verdict).
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov D=configs/datasets
rm -f agent/logs/HOP.done
agent/bench_local.sh $P.yml $D/northstar_ko+en-en_devlong.yml PROV-ns_devlong || echo "RUN FAILED base ns"
agent/bench_local.sh ${P}_hop05a3.yml $D/northstar_ko+en-en_devlong.yml HOP-ns_devlong || echo "RUN FAILED ns"
agent/bench_local.sh ${P}_hop05a3.yml $D/northstar-v3_ko+en-en_devlong.yml HOP-v3_devlong || echo "RUN FAILED v3"
touch agent/logs/HOP.done
