#!/usr/bin/env bash
until [ -f agent/logs/sb_q1.done ]; do sleep 10; done
bash agent/as02/run.sh sb_q2 fast \
  configs/pipelines/asr.cohere-2b+mt.hy-mt2-1.8b_lid_ctx0_ep0_mtcpu.yml configs/datasets/northstar_ko+en-en_dev.yml SB-2b-ns_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_beam4.yml configs/datasets/northstar_ko+en-en_dev.yml SB-beam4-ns_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_beam4.yml configs/datasets/northstar-v3_ko+en-en_dev.yml SB-beam4-v3_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_beam4.yml configs/datasets/northstar-v3_ko+en-ko_dev.yml SB-beam4-v3_kodev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_rd15.yml configs/datasets/northstar_ko+en-en_dev.yml SB-rd15-ns_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_rd15.yml configs/datasets/northstar-v3_ko+en-en_dev.yml SB-rd15-v3_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_clean.yml configs/datasets/northstar_ko+en-en_dev.yml SB-clean-ns_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_clean.yml configs/datasets/northstar-v3_ko+en-en_dev.yml SB-clean-v3_dev
