#!/usr/bin/env bash
# usage: agent/as02/run.sh <marker-name> <pace: fast|realtime> <pipeline> <dataset> <tag> [<pipeline> <dataset> <tag> ...]
set -uo pipefail
cd "$(dirname "$0")/../.."
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
export PYTHONUNBUFFERED=1
marker=agent/logs/$1.done; pace=$2; shift 2
rm -f "$marker"
[[ $pace == fast ]] && export STITY_BENCH_PACE=fast || unset STITY_BENCH_PACE
while (($# >= 3)); do
  agent/bench_local.sh "$1" "$2" "$3" >> "agent/logs/$(basename "$marker" .done).log" 2>&1
  echo "$3 EXIT=$?" >> "$marker.part"
  shift 3
done
mv "$marker.part" "$marker"
