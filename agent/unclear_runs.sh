#!/usr/bin/env bash
# Surer script switches and unclear lines: street clips, then chaos and the original northstar.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
rm -f agent/logs/UNCLEAR-wild.done agent/logs/UNCLEAR-all.done
base=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed_runon30_unclear20.yml
dir=$(mktemp -d); for v in 4l44GWA6o9I MM4pF9zOzeQ; do ln -s "$STITY_DATA_ROOT/northstar-wild/audio/$v.wav" "$dir/"; done
uv run --project bench python -u agent/wild_run.py "$base" "$dir" agent/asrlab/wild_unclear.jsonl > agent/logs/wild_unclear.log 2>&1
echo "exit $?" > agent/logs/UNCLEAR-wild.done
for d in northstar-chaos_ko+en-en_devlong:UNCLEAR-chaos northstar_ko+en-en_devlong:UNCLEAR-ns; do
  STITY_BENCH_PACE=fast agent/bench_local.sh "$base" configs/datasets/${d%:*}.yml ${d#*:} || echo "FAILED $d"
done
touch agent/logs/UNCLEAR-all.done
