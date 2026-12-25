#!/usr/bin/env bash
# Exp 123: 100% Local Zero-API-Cost Simultaneous Translator (Compiled fast_fp8 + local Hy-MT2-1.8B 4-bit on single 6 GB GPU).
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a; . ./.env; set +a
export STITY_BENCH_PACE=realtime

CFG=asr.cohere-2b+mt.hy-mt2-1.8b_lid_ep0_fm4_sguard_beam2_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_uend_hop05a3_rehear_ahead_fastfp8_mm15b2_fharv_spec_espeak_cemit_s1_local4bit

bash agent/bench_local.sh "$CFG" northstar_ko+en-en_devlong RT-EXP123-LOCAL-FP8
echo "DONE" > agent/logs/exp123.done
