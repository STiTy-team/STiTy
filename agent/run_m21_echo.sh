#!/bin/bash
# CPU only, one recognizer process. Leaves agent/logs/m21/{build,asr}.log and asr.done.
cd "$(dirname "$0")/.." || exit 1
M=/home/hyoungjoojin/Desktop/projects/skkai/STiTy
mkdir -p agent/logs/m21; rm -f agent/logs/m21/asr.done
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
[ -f agent/logs/m21/spoken.json ] || nice -n 15 $M/bench/.venv/bin/python -u agent/m21_echo_probe.py build >> agent/logs/m21/build.log 2>&1 || exit 1
M21_THREADS=6 OMP_NUM_THREADS=6 nice -n 15 $M/core/components/transcription/cohere/.venv/bin/python -u agent/m21_echo_probe.py asr >> agent/logs/m21/asr.log 2>&1 && touch agent/logs/m21/asr.done
