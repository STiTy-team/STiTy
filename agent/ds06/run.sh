#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
export STITY_BENCH_PACE=fast
D=configs/datasets/northstar_ko+en-en_dev30.yml
run() {
  local cfg=$1 tag=$2 s
  s=$(date +%s)
  agent/bench_local.sh "configs/pipelines/$cfg.yml" $D "$tag"
  local rc=$?
  cp /tmp/cohere-worker.log "agent/logs/$tag-fast.worker.log" 2>/dev/null
  echo "$tag rc=$rc wall_sec=$(( $(date +%s) - s ))" >> agent/logs/ds06.walls
}
[[ ${SKIP_GPU:-} ]] || run asr.cohere-nano+mt.hy-mt2-1.8b DS-06-gpu-dev30
run asr.cohere-nano+mt.hy-mt2-1.8b_asrcpu DS-06-asrcpu-dev30
run asr.cohere-nano+mt.hy-mt2-1.8b_cpu DS-06-cpu-dev30
echo done > agent/logs/ds06.done
