#!/usr/bin/env bash
# Transcriber-only runs of one or more pipelines. usage: agent/gap_asr.sh LABEL CONFIG_SUFFIX DATASET [...]
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast STITY_S3_BUCKET= DISCORD_WEBHOOK_URL=
label=$1; suffix=$2; shift 2
rm -f "agent/logs/$label.done"
for data in "$@"; do
  c=configs/pipelines/asr.cohere-2b_lid_ep0_fm4_sguard_beam2_$suffix.yml; d=configs/datasets/$data.yml
  run=$(uv run --project bench python -m bench --config "$c" --dataset "$d" --print-run-dir)
  uv run --project bench python -m bench --config "$c" --dataset "$d" || echo "RUN-FAILED $data"
  dest=agent/runs/$(date +%m%d-%H%M%S)-ASR-$label-$data-fast
  cp -r "$run" "$dest"; cp /tmp/cohere-worker.log "$dest/worker.log"; echo "DONE $dest"
done
touch "agent/logs/$label.done"
