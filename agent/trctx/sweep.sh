#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
bash agent/as02/run.sh trctx_sweep fast \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid.yml configs/datasets/northstar_ko+en-en_dev30.yml TR-CTX-base-dev30 \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid.yml configs/datasets/northstar_ko+en-en_dev.yml TR-CTX-base-dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0.yml configs/datasets/northstar_ko+en-en_dev.yml TR-CTX-ctx0-dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx1.yml configs/datasets/northstar_ko+en-en_dev.yml TR-CTX-ctx1-dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx2.yml configs/datasets/northstar_ko+en-en_dev.yml TR-CTX-ctx2-dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx3.yml configs/datasets/northstar_ko+en-en_dev.yml TR-CTX-ctx3-dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid.yml configs/datasets/northstar_ko+en-en_devlong.yml TR-CTX-base-devlong \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0.yml configs/datasets/northstar_ko+en-en_devlong.yml TR-CTX-ctx0-devlong \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx1.yml configs/datasets/northstar_ko+en-en_devlong.yml TR-CTX-ctx1-devlong \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx2.yml configs/datasets/northstar_ko+en-en_devlong.yml TR-CTX-ctx2-devlong \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx3.yml configs/datasets/northstar_ko+en-en_devlong.yml TR-CTX-ctx3-devlong
