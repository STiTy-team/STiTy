#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
until [ -f agent/logs/trctx_sweep.done ]; do sleep 10; done
bash agent/as02/run.sh trctx_sweep2 fast \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0.yml configs/datasets/northstar_ko+en-en_dev.yml TR-CTX-ctx0-dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx1.yml configs/datasets/northstar_ko+en-en_dev.yml TR-CTX-ctx1-dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx2.yml configs/datasets/northstar_ko+en-en_dev.yml TR-CTX-ctx2-dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx3.yml configs/datasets/northstar_ko+en-en_dev.yml TR-CTX-ctx3-dev
