#!/usr/bin/env bash
until [ -f agent/logs/sb_q3.done ]; do sleep 10; done
bash agent/as02/run.sh sb_q4 fast \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam4.yml configs/datasets/northstar_ko+en-en_dev.yml SB-abeam4-ns_dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_abeam4.yml configs/datasets/northstar-v3_ko+en-en_dev.yml SB-abeam4-v3_dev
