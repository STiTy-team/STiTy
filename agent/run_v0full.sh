#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
agent/bench_local.sh configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b.yml configs/datasets/northstar_ko+en-en_items.yml v0-full-B0-P-items-en
echo "EXIT=$?" > agent/logs/v0full.done
