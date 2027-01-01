#!/usr/bin/env bash
# usage: hear_all.sh WORK_DIR QWEN_MODEL_DIR  (one recognizer at a time on the GPU; rerun to resume)
set -uo pipefail
work=$1 qwen=$2
here=$(cd "$(dirname "$0")" && pwd)
repo=/home/hyoungjoojin/Desktop/projects/skkai/STiTy
export QWEN_ASR_ROOT=$repo/Qwen3-ASR HEAR_DEVICE=cuda HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
whisper=$(ls -d ~/.cache/huggingface/hub/models--openai--whisper-large-v3-turbo/snapshots/*)
rm -f "$work/hear.done"
nice "$repo/bench/.venv/bin/python" -u "$here/hear_turns.py" whisper "$work" "$whisper"
nice "$repo/bench/.venv/bin/python" -u "$here/hear_turns.py" qwen "$work" "$qwen"
touch "$work/hear.done"
