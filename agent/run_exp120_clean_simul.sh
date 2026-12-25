#!/usr/bin/env bash
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a; . ./.env; set +a
export STITY_BENCH_PACE=realtime

CFG_FP8=asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try1_uend_prov_hop05a3_rehear_ahead_fastfp8_mm15b2_fharv_spec_espeak_cemit_s1_fb4bit
CFG_BF16=asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try1_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec_espeak_cemit_s1

bash agent/bench_local.sh "$CFG_FP8" northstar_ko+en-en_devlong RT-EXP120-FP8-FB4BIT
bash agent/bench_local.sh "$CFG_BF16" northstar_ko+en-en_devlong RT-EXP120-BF16-2

echo "DONE" > agent/logs/exp120b.done
