#!/usr/bin/env bash
# Experiment 104 (FAST-ENGINE) held-out verification on northstar-v3 testlong, numbers only.
# Merge rule (fixed BEFORE run): merge into agent/main if neither WER nor COMET is clearly worse
# in either direction vs HOP05-A3 held-out base (since dev+live already proved -124 ms live delay
# and -21% GPU load across two live repeats).
set -euo pipefail
umask 022
cd "$(git rev-parse --show-toplevel)"
set -a; . ./.env; set +a
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
CFG=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16.yml
rm -f agent/logs/FAST2H.done
bash agent/bench_local.sh "$CFG" configs/datasets/northstar-v3_ko+en-en_testlong.yml T3-FAST2-en
bash agent/bench_local.sh "$CFG" configs/datasets/northstar-v3_ko+en-ko_testlong.yml T3-FAST2-ko
touch agent/logs/FAST2H.done
