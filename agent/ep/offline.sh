#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
until [ -f agent/ep/base.done ]; do sleep 20; done
NS=$(grep '^northstar_ko+en-en_dev ' agent/ep/base.list | awk '{print $3}')
V3=$(grep '^northstar-v3_ko+en-en_dev ' agent/ep/base.list | awk '{print $3}')
uv run --project core/components/transcription/cohere python -u agent/ep/offline_ends.py "$NS" --ids agent/splits_northstar.json:dev_ids --out agent/ep/offline_ns_dev.jsonl > agent/ep/offline_ns.log 2>&1
uv run --project core/components/transcription/cohere python -u agent/ep/offline_ends.py "$V3" --out agent/ep/offline_v3_dev.jsonl > agent/ep/offline_v3.log 2>&1
echo "EXIT=$?" > agent/ep/offline.done
