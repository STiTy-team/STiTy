#!/usr/bin/env bash
bash agent/as02/run.sh sb_q7 fast \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam2.yml configs/datasets/northstar-v3_ko+en-ko_dev.yml SB-abeam2-v3_kodev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam2.yml configs/datasets/northstar_ko+en-ko_dev.yml SB-abeam2-ns_kodev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam2.yml configs/datasets/northstar-v3_ko+en-en_devlong.yml SB-abeam2-v3_devlong \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam2.yml configs/datasets/northstar-v3_ko+en-en_test.yml SB-abeam2-en_test \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam2.yml configs/datasets/northstar-v3_ko+en-ko_test.yml SB-abeam2-ko_test
