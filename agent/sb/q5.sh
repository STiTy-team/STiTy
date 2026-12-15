#!/usr/bin/env bash
until [ -f agent/logs/sb_q4.done ]; do sleep 10; done
bash agent/as02/run.sh sb_q5 fast \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_clean.yml configs/datasets/northstar-v3_ko+en-ko_dev.yml SB-clean-v3_kodev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_clean.yml configs/datasets/northstar_ko+en-ko_dev.yml SB-clean-ns_kodev
