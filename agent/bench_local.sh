#!/usr/bin/env bash
# One bench run on this machine with S3 upload and Discord turned off.
# usage: agent/bench_local.sh <pipeline name or .yml path> <dataset name or .yml path> [tag]
# Writes the bench log to agent/logs/<stamp>_<tag>.log, copies the finished run (bench overwrites its own
# run dir on the next run of the same pair) to agent/runs/<stamp>-<tag>/ and prints that path last.
# STITY_BENCH_PACE=fast feeds audio as fast as the pipeline takes it (quality screening only: text, COMET,
# WER and counts match real time; latency metrics do not) and appends -fast to the tag.
set -euo pipefail
config=${1:?pipeline}; dataset=${2:?dataset}; tag=${3:-run}
[[ ${STITY_BENCH_PACE:-realtime} == fast && $tag != *-fast ]] && tag="$tag-fast"
root=$(git rev-parse --show-toplevel); cd "$root"
while [[ -n ${STITY_GPU_HOLD:=/mnt/T7/skkai/scratch/gpu.hold} && -f $STITY_GPU_HOLD ]]; do sleep 1; done
mkdir -p agent/logs agent/runs
log="agent/logs/$(date +%Y%m%dT%H%M%S)_${tag}.log"

# Empty values in the shell win over .env (python-dotenv does not override), and bench treats
# an empty STITY_S3_BUCKET as "no bucket": nothing is uploaded, config names are checked locally.
export STITY_S3_BUCKET= DISCORD_WEBHOOK_URL=
: "${STITY_DATA_ROOT:?set STITY_DATA_ROOT to the datasets checkout}"

# bench refuses to run with uncommitted changes under core/ bench/ Qwen3-ASR/ (bench/source.py).
if [[ -n $(git status --porcelain -- core bench Qwen3-ASR ':(exclude)bench/runs' ':(exclude,glob)**/*.md') ]]; then
  echo "uncommitted changes under core/ bench/ Qwen3-ASR/: commit them on your agent branch first" >&2
  exit 2
fi

run_dir=$(uv run --project bench python -m bench --config "$config" --dataset "$dataset" --print-run-dir)
{
  echo "=== $(date -Is) $config x $dataset @ $(git rev-parse --short HEAD) -> $run_dir"
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
  uv run --project bench python -m bench --config "$config" --dataset "$dataset"
  uv run --project bench/metrics/comet python -m bench.metrics.comet --run-dir "$run_dir"
} 2>&1 | tee "$log"
status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$run_dir/summary.json")
dest="agent/runs/$(date +%m%d-%H%M%S)-${tag}"
cp -r "$run_dir" "$dest"
echo "status=$status"
echo "$dest"
