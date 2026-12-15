#!/usr/bin/env bash
until [ -f agent/logs/sb_q5.done ]; do sleep 10; done
bash agent/as02/run.sh sb_q6 fast \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam4.yml configs/datasets/northstar-v3_ko+en-ko_dev.yml SB-abeam4-v3_kodev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam8.yml configs/datasets/northstar_ko+en-en_dev.yml SB-abeam8-ns_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam8.yml configs/datasets/northstar-v3_ko+en-en_dev.yml SB-abeam8-v3_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam2.yml configs/datasets/northstar_ko+en-en_dev.yml SB-abeam2-ns_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam2.yml configs/datasets/northstar-v3_ko+en-en_dev.yml SB-abeam2-v3_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam4.yml configs/datasets/northstar_ko+en-ko_dev.yml SB-abeam4-ns_kodev
