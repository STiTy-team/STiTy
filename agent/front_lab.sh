#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1
rm -f agent/logs/FRONT.done
uv run --project bench python agent/front_make.py /tmp/claude-1000/s/470719498374/scratchpad/front && uv run --project core/components/transcription/cohere python agent/front_lab.py /tmp/claude-1000/s/470719498374/scratchpad/front agent/asrlab/front.jsonl
echo "exit $?" > agent/logs/FRONT.done
