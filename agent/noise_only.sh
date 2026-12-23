#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
rm -f agent/logs/NOISE.done
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise
for v in "${@:-_open_gate50_loopesc_gap15_newc25_mixed}"; do
  echo "== mainline$v"
  uv run --project bench python agent/noise_only.py $P$v.yml agent/asrlab/noise$v.json 2>&1 | grep -E 'spoken|SPOKEN|held|Error|Traceback|line '
done
touch agent/logs/NOISE.done
