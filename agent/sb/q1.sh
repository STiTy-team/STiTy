#!/usr/bin/env bash
bash agent/as02/run.sh sb_q1 fast \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0.yml configs/datasets/northstar_ko+en-en_dev.yml SB-base-ns_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_actx20.yml configs/datasets/northstar_ko+en-en_dev.yml SB-actx20-ns_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_actx20.yml configs/datasets/northstar-v3_ko+en-en_dev.yml SB-actx20-v3_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_actx50.yml configs/datasets/northstar_ko+en-en_dev.yml SB-actx50-ns_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_actx50.yml configs/datasets/northstar-v3_ko+en-en_dev.yml SB-actx50-v3_dev
