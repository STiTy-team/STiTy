#!/usr/bin/env bash
# Chinese and Japanese streaming fix: the same street recordings, then chaos and the original northstar for regressions.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
rm -f agent/logs/CJK*.done
base=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15
dir=$(mktemp -d); for v in 4l44GWA6o9I MM4pF9zOzeQ; do ln -s "$STITY_DATA_ROOT/northstar-wild/audio/$v.wav" "$dir/"; done
uv run --project bench python -u agent/wild_run.py ${base}_newc25_mixed_runon30.yml "$dir" agent/asrlab/wild_runon.jsonl > agent/logs/wild_runon.log 2>&1
touch agent/logs/CJK-wild.done
for d in northstar-chaos_ko+en-en_devlong:RUNON-chaos northstar_ko+en-en_devlong:RUNON-ns; do
  STITY_BENCH_PACE=fast agent/bench_local.sh ${base}_newc25_mixed_runon30.yml configs/datasets/${d%:*}.yml ${d#*:}
done
touch agent/logs/CJK.done
