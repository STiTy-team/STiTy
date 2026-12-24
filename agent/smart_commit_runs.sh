#!/usr/bin/env bash
# Experiment 106 (SMART-COMMIT / sure_end_margin=1.5 + beam2_bare + no digits):
# Merge rule (fixed BEFORE run):
#   1. Dev screening (ns_devlong, v3_devlong, northstar-chaos fast): WER and COMET not clearly worse vs FAST-ENGINE mainline, chaos false-spoken lines not worse, delay clearly lower.
#   2. Live northstar (2 repeats): mean longyaal_ca_ms clearly lower by >= 200 ms (< 3465 ms vs 3665 ms mainline).
#   3. Held-out northstar-v3 testlong (both directions, separate script ONLY if dev+live pass):
#      WER NOT clearly worse (CI95 lower <= 0.000), COMET not clearly worse, delay lower in both directions.
set -euo pipefail
umask 022
cd "$(git rev-parse --show-toplevel)"
set -a; . ./.env; set +a
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets
CFG=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2.yml
rm -f agent/logs/SC_DEV.done
STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar_ko+en-en_devlong MM15B2-ns_devlong
STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar-v3_ko+en-en_devlong MM15B2-v3_devlong
STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar-chaos_ko+en-en_devlong MM15B2-chaos
bash agent/bench_local.sh "$CFG" northstar_ko+en-en_devlong RT-MM15B2-1
bash agent/bench_local.sh "$CFG" northstar_ko+en-en_devlong RT-MM15B2-2
touch agent/logs/SC_DEV.done
