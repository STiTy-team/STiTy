#!/usr/bin/env bash
P=configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0.yml
D=configs/datasets
bash agent/as02/run.sh sb_t3ep fast $P $D/northstar-v3_ko+en-en_test.yml SB-ep0-en_test $P $D/northstar-v3_ko+en-ko_test.yml SB-ep0-ko_test
