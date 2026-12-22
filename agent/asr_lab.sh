#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"; mkdir -p agent/asrlab
for s in ns v3; do uv run --project core/components/transcription/cohere python -u agent/asr_lab.py --set $s --out agent/asrlab/$s.jsonl; done > agent/logs/asr_lab.log 2>&1
touch agent/asrlab/DONE
