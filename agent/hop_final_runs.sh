#!/usr/bin/env bash
# Live speed, then held-out, for decoding every 0.5 s with three matching decodes. Rules fixed before the runs:
# live: both candidate runs have a lower delay with computing (longyaal_ca_ms) than all three mainline runs (RT-PROV-1, -2, -3).
# held-out, both directions, against T3-PROV: word errors not worse (compare.py verdict) and the COMET interval above -0.02.
# Merge only if both hold.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise
S=open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov D=configs/datasets
rm -f agent/logs/HOPF.done
agent/bench_local.sh ${P}_async_commit_${S}_hop05a3.yml $D/northstar_ko+en-en_devlong.yml RT-HOP-1 || echo "RUN FAILED live 1"
agent/bench_local.sh ${P}_async_commit_$S.yml $D/northstar_ko+en-en_devlong.yml RT-PROV-3 || echo "RUN FAILED live mainline"
agent/bench_local.sh ${P}_async_commit_${S}_hop05a3.yml $D/northstar_ko+en-en_devlong.yml RT-HOP-2 || echo "RUN FAILED live 2"
for l in en ko; do STITY_BENCH_PACE=fast agent/bench_local.sh ${P}_${S}_hop05a3.yml $D/northstar-v3_ko+en-${l}_testlong.yml T3-HOP-$l || echo "RUN FAILED t3 $l"; done
touch agent/logs/HOPF.done
