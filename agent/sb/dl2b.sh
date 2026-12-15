#!/usr/bin/env bash
core/components/transcription/cohere/.venv/bin/hf download CohereLabs/cohere-transcribe-2.0 --exclude "tests/*" --exclude "assets/*" > agent/sb/dl2b.log 2>&1
echo "rc=$?" > agent/sb/dl2b.done
