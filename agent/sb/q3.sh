#!/usr/bin/env bash
until [ -f agent/logs/sb_q2.done ]; do sleep 10; done
bash agent/as02/run.sh sb_q3 fast \
  configs/pipelines/asr.cohere-2b+mt.hy-mt2-1.8b_lid_ctx0_ep0_mtcpu.yml configs/datasets/northstar-v3_ko+en-en_dev.yml SB-2b-v3_dev
