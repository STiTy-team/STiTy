#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"
until [ -f agent/asrlab/whisper-large-v3-turbo.dl ]; do sleep 1; done
uv run --project bench python -u agent/asr_lab_other.py --model openai/whisper-large-v3-turbo --key whisper
until [ -f agent/asrlab/Qwen3-ASR-1.7B.dl ]; do sleep 1; done
uv run --project bench python -u agent/asr_lab_other.py --model Qwen/Qwen3-ASR-1.7B --key qwen
uv run --project bench python -u agent/asr_lab_other.py --model Qwen/Qwen3-ASR-1.7B --key qwen-ctx --context-from qwen
touch agent/asrlab/DONE2
