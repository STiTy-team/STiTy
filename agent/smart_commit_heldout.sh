#!/usr/bin/env bash
# Experiment 106 (SMART-COMMIT / sure_end_margin=1.5) held-out verification on northstar-v3 testlong, numbers only.
# Merge rule (fixed BEFORE run):
#   Merge into agent/main if:
#   1. Held-out delay (longyaal_ms) falls in both directions vs FAST-ENGINE mainline (T3-FAST2).
#   2. Held-out WER is NOT clearly worse (verdict != worse, CI95 lower <= 0.0).
#   3. Held-out COMET is NOT clearly worse in either direction.
set -euo pipefail
umask 022
cd "$(git rev-parse --show-toplevel)"
set -a; . ./.env; set +a
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
CFG=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2.yml
rm -f agent/logs/SC_H.done
bash agent/bench_local.sh "$CFG" configs/datasets/northstar-v3_ko+en-en_testlong.yml T3-MM15B2-en
bash agent/bench_local.sh "$CFG" configs/datasets/northstar-v3_ko+en-ko_testlong.yml T3-MM15B2-ko
touch agent/logs/SC_H.done
