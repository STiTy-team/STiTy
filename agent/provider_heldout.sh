#!/usr/bin/env bash
# Held-out check for the steady provider, both directions (numbers only).
# Merge rule, fixed before the runs: word errors unchanged and the COMET interval above -0.02 in both directions,
# into English against each of the three saved runs with the same lines. Delay is reported only.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
rm -f agent/logs/PROVT3.done
for l in en ko; do
  agent/bench_local.sh configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov.yml configs/datasets/northstar-v3_ko+en-${l}_testlong.yml T3-PROV-$l || echo "RUN FAILED $l"
done
touch agent/logs/PROVT3.done
