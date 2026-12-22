#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"
uv run --project core/components/transcription/cohere python -u agent/lang_race.py --out agent/asrlab/race.jsonl
touch agent/asrlab/RACE.done
