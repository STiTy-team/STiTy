#!/usr/bin/env bash
# Translation from one steady provider first (others as backup), against the default routing.
# Rule, fixed before the runs: both live candidate runs have a lower delay with computing (longyaal_ca_ms) than both live
# mainline runs, word errors are unchanged, and on the long dev set the COMET interval stays above -0.02.
cd "$(git rev-parse --show-toplevel)"
export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1
P=configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise
S=open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend D=configs/datasets
rm -f agent/logs/PROV.done
for i in 1 2; do
  agent/bench_local.sh ${P}_async_commit_$S.yml $D/northstar_ko+en-en_devlong.yml RT-M4-$i || echo "RUN FAILED live mainline $i"
  agent/bench_local.sh ${P}_async_commit_${S}_prov.yml $D/northstar_ko+en-en_devlong.yml RT-PROV-$i || echo "RUN FAILED live candidate $i"
done
STITY_BENCH_PACE=fast agent/bench_local.sh ${P}_${S}_prov.yml $D/northstar-v3_ko+en-en_devlong.yml PROV-v3_devlong || echo "RUN FAILED v3"
touch agent/logs/PROV.done
