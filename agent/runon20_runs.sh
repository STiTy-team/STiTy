#!/usr/bin/env bash
# Run-ons cut at 20 words: street clips, chaos, original northstar.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
rm -f agent/logs/RUNON20-wild.done agent/logs/RUNON20-all.done
base=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed_runon20_unclear25.yml
dir=$(mktemp -d); for v in 4l44GWA6o9I MM4pF9zOzeQ; do ln -s "$STITY_DATA_ROOT/northstar-wild/audio/$v.wav" "$dir/"; done
uv run --project bench python -u agent/wild_run.py "$base" "$dir" agent/asrlab/wild_runon20.jsonl > agent/logs/wild_runon20.log 2>&1
echo "exit $?" > agent/logs/RUNON20-wild.done
for d in northstar-chaos_ko+en-en_devlong:RUNON20-chaos northstar_ko+en-en_devlong:RUNON20-ns; do
  STITY_BENCH_PACE=fast agent/bench_local.sh "$base" configs/datasets/${d%:*}.yml ${d#*:} || echo "FAILED $d"
done
touch agent/logs/RUNON20-all.done
