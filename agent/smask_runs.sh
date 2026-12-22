#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)"; export STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets PYTHONUNBUFFERED=1 STITY_BENCH_PACE=fast
P=configs/pipelines/asr.cohere-2b+mt.none_lid_ep0_fm4_sguard_beam2_smask.yml
while read -r d tag; do agent/bench_local.sh $P configs/datasets/$d.yml SMASK-$tag; echo "== $tag $(date +%T)"; done <<'L'
northstar_ko+en-en_dev ns_dev
northstar_ko+en-en_devlong_cafe_restaurant cafe_rest_long
northstar_ko+en-en_devlong_cafe_heavy cafe_heavy_long
northstar_ko+en-en_dev_cafe_restaurant cafe_rest_items
northstar-v3_ko+en-en_devlong v3_devlong
L
touch agent/logs/SMASK.done
