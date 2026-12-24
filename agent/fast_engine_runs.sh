#!/usr/bin/env bash
# Experiment 104 (FAST-ENGINE): BF16 + folded Conformer BatchNorm + compiled encoder + fused CUDA-graph decoder.
# Merge rule (fixed BEFORE run):
#   1. Dev screening (ns_devlong, v3_devlong fast): WER and COMET not clearly worse vs mainline.
#   2. Live northstar (2 repeats): longyaal_ca_ms clearly lower (mean < 3700 ms vs 3789 ms mainline) and blocking RTF clearly lower.
#   3. Held-out (only after dev+live pass, separate script): WER and COMET not clearly worse, RTF lower.
set -euo pipefail
umask 022
cd "$(git rev-parse --show-toplevel)"
set -a; . ./.env; set +a
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets
CFG=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16.yml
rm -f agent/logs/FAST_DEV.done
STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar_ko+en-en_devlong FASTBF16-ns_devlong
STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar-v3_ko+en-en_devlong FASTBF16-v3_devlong
bash agent/bench_local.sh "$CFG" northstar_ko+en-en_devlong RT-FASTBF16-1
bash agent/bench_local.sh "$CFG" northstar_ko+en-en_devlong RT-FASTBF16-2
touch agent/logs/FAST_DEV.done
