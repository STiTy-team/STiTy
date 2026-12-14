#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
uv run --project core/components/transcription/cohere python -u agent/as02/probe_lid.py \
  agent/runs/1214-201530-v0-full-B0-P-items-en --ids agent/splits_northstar.json:dev_ids --langs ko,en \
  --out agent/as02/probe_dev.jsonl > agent/logs/as02_probe.log 2>&1
echo "EXIT=$?" > agent/logs/as02_probe.done
