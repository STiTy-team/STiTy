#!/usr/bin/env bash
# Transcriber-only check of the loop escape on the four chaos conversations that got stuck.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast STITY_S3_BUCKET= DISCORD_WEBHOOK_URL=
c=configs/pipelines/asr.cohere-2b_lid_ep0_fm4_sguard_beam2_open_loopesc.yml d=configs/datasets/northstar-chaos_open-en_devlong_loops.yml
run=$(uv run --project bench python -m bench --config $c --dataset $d --print-run-dir)
uv run --project bench python -m bench --config $c --dataset $d && cp -r "$run" agent/runs/$(date +%m%d-%H%M%S)-ASR-LOOPESC-fast
touch agent/logs/LOOPS.done
