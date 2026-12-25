#!/usr/bin/env bash
# Pre-committed Exp 117 merge rule:
#   1. Live ns_devlong WER == 0.1140 (0.0000 WER delta vs baseline; zero ASR change).
#   2. Live ns_devlong longyaal_ca_ms <= 3,150 ms (>= 160 ms faster than 3,311-3,367 ms mainline).
#   3. Live ns_devlong COMET >= 0.780 (within <= 0.008 of 0.788 baseline).
#   4. Zero duplicate speech; manually inspect every [EARLY-SPEAK-DIFF] / [EARLY-SPEAK-EXTEND] line.
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a; . ./.env; set +a
export STITY_BENCH_PACE=realtime

CFG_A=asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec_espeak
CFG_B=asr.cohere-2b+mt.deepseek-v4.1-flash-1214_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try1_uend_lat_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec_espeak

bash agent/bench_local.sh "$CFG_A" northstar_ko+en-en_devlong RT-ESPEAK-1
bash agent/bench_local.sh "$CFG_B" northstar_ko+en-en_devlong RT-ESPEAK-1214-1

echo "DONE" > agent/logs/exp117.done
