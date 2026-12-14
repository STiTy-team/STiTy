#!/usr/bin/env bash
# Variant A (always decode in the chosen configured language) on dev and devlong, from its wip commit.
set -uo pipefail
cd "$(dirname "$0")/../.."
rm -f agent/logs/as02_A_back.done
git checkout -q fbdbe7b2 || exit 1
git show e0a722ca:configs/datasets/northstar_ko+en-en_devlong.yml > configs/datasets/northstar_ko+en-en_devlong.yml
bash agent/as02/run.sh as02_A fast \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid.yml configs/datasets/northstar_ko+en-en_dev.yml AS-02A-dev \
  configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b_lid.yml configs/datasets/northstar_ko+en-en_devlong.yml AS-02A-devlong
git checkout -q agent/x/AS-02
echo done > agent/logs/as02_A_back.done
