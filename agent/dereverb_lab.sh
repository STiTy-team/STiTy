#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"
rm -f agent/logs/DEREVERB.done
until [ -f agent/logs/T3.done ]; do sleep 3; done
uv run --project core/components/transcription/cohere python -u agent/dereverb_lab.py agent/asrlab/dereverb.jsonl
echo "exit $?" > agent/logs/DEREVERB.done
