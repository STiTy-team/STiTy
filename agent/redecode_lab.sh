#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"
rm -f agent/logs/REDECODE.done
NS=$(ls -d agent/runs/*-M3-ns_devlong-fast | tail -1) V3=$(ls -d agent/runs/*-M3-v3_devlong-fast | tail -1)
PYTHONUNBUFFERED=1 uv run --project core/components/transcription/cohere python agent/redecode_lab.py agent/asrlab/redecode.jsonl "$NS" "$V3" && uv run --project bench python agent/redecode_score.py agent/asrlab/redecode.jsonl "$NS" "$V3"
touch agent/logs/REDECODE.done
