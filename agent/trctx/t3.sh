#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
until [ -f agent/logs/trctx_sweep2.done ]; do sleep 10; done
bash agent/as02/run.sh trctx_t3 fast \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid.yml configs/datasets/northstar_ko+en-en_test.yml TR-CTX-base-test \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0.yml configs/datasets/northstar_ko+en-en_test.yml TR-CTX-ctx0-test \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid.yml configs/datasets/northstar_ko+en-en_testlong.yml TR-CTX-base-testlong \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0.yml configs/datasets/northstar_ko+en-en_testlong.yml TR-CTX-ctx0-testlong
bash agent/as02/run.sh trctx_rt realtime \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid.yml configs/datasets/northstar_ko+en-en_devlong.yml TR-CTX-base-devlong-rt \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0.yml configs/datasets/northstar_ko+en-en_devlong.yml TR-CTX-ctx0-devlong-rt
