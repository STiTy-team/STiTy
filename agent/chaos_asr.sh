#!/usr/bin/env bash
# Transcriber-only runs (no translator, no API cost), audio fed as fast as it is taken. Clean northstar is the regression check.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast STITY_S3_BUCKET= DISCORD_WEBHOOK_URL=
for job in "open northstar-chaos_open-en_devlong" "base northstar-chaos_ko+en-en_devlong" "open northstar_ko+en-en_devlong"; do
  read -r kind data <<< "$job"
  c=configs/pipelines/asr.cohere-2b_lid_ep0_fm4_sguard_beam2_$kind.yml; d=configs/datasets/$data.yml
  run=$(uv run --project bench python -m bench --config $c --dataset $d --print-run-dir)
  uv run --project bench python -m bench --config $c --dataset $d
  dest=agent/runs/$(date +%m%d-%H%M%S)-ASR-$kind-$data-fast
  cp -r "$run" "$dest"; echo "DONE $dest"
done
touch agent/logs/CHAOS_ASR.done
