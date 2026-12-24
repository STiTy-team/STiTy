#!/usr/bin/env bash
# The merged 0.5 s decode (HOP05-A3) on noisy scenes and street recordings, which its merge check left out.
# Rule, fixed before the runs: it stays the mainline if, against the 1 s decode on the same scenes,
# the share of false lines spoken as sure rises by no more than 5 points, the share of real lines spoken as sure falls by no
# more than 5 points, and chaos COMET for guests and hosts falls by no more than 0.02 each. Otherwise it is taken out again.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov
rm -f agent/logs/HOPN.done
for v in "PROV " "HOP _hop05a3"; do
  set -- $v
  STITY_BENCH_PACE=fast agent/bench_local.sh $P$2.yml configs/datasets/northstar-chaos_ko+en-en_devlong.yml $1-chaos || echo "RUN FAILED chaos $1"
  uv run --project bench python -u agent/wild_run.py $P$2.yml $STITY_DATA_ROOT/northstar-wild/audio agent/asrlab/wild_$1.jsonl > agent/logs/wild_$1.log 2>&1 || echo "RUN FAILED wild $1"
done
touch agent/logs/HOPN.done
