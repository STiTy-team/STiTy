#!/usr/bin/env bash
# Pre-committed Exp 118 merge rule:
#   1. Live ns_devlong WER == 0.1140 (0.0000 WER delta; zero ASR regression).
#   2. Live ns_devlong longyaal_ca_ms <= 3,020 ms (beats vela@v2 3,038 ms on exact same dev4 scenes!).
#   3. Live ns_devlong COMET >= 0.780 (within <= 0.008 of 0.788 baseline).
#   4. Inspect every [EARLY-SPEAK-*] and clause-emit line for zero duplicate speech / meaning flips.
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a; . ./.env; set +a
export STITY_BENCH_PACE=realtime

CFG_B=asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try1_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec_espeak_cemit
CFG_C=asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try1_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec_espeak_cemit_s1

bash agent/bench_local.sh "$CFG_B" northstar_ko+en-en_devlong RT-CEMIT-1
bash agent/bench_local.sh "$CFG_C" northstar_ko+en-en_devlong RT-CEMIT-S1-1

echo "DONE" > agent/logs/exp118.done
