#!/usr/bin/env bash
# usage: agent/ep/rankall.sh LABEL NS_DEV_RUN V3_DEV_RUN
set -euo pipefail
cd "$(dirname "$0")/../.."
L=$1
uv run --project bench python -I agent/ep/rank.py "$2" --ids agent/splits_northstar.json:dev_ids --offline agent/ep/offline_ns_dev.jsonl --endpoint --json agent/ep/rank/ns_dev_$L.json --cases agent/ep/rank/ns_dev_${L}_cases.jsonl --per-group agent/ep/rank/ns_dev_${L}_group.json --per-item agent/ep/rank/ns_dev_${L}_item.json
[ -n "${3:-}" ] && uv run --project bench python -I agent/ep/rank.py "$3" --offline agent/ep/offline_v3_dev.jsonl --endpoint --json agent/ep/rank/v3_dev_$L.json --cases agent/ep/rank/v3_dev_${L}_cases.jsonl --per-group agent/ep/rank/v3_dev_${L}_group.json --per-item agent/ep/rank/v3_dev_${L}_item.json
