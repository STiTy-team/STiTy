#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
RUN=${1:?run dir}
uv run --project core/components/transcription/cohere python -u agent/offline_cohere.py "$RUN" \
  --ids agent/splits_northstar.json:dev_ids --out agent/as01/offline_dev.jsonl
echo "EXIT=$?" > agent/logs/offline.done
