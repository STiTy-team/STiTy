#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
P=configs/pipelines/asr.cohere-nano+mt.hy-mt2-1.8b
D=configs/datasets
bash agent/as02/run.sh t3v3_check fast \
  $P.yml $D/northstar_ko+en-en_dev30.yml T3V3-B0P-dev30 \
  ${P}_lid.yml $D/northstar_ko+en-en_dev30.yml T3V3-lid-dev30
args=()
for ds in northstar-v3_ko+en-en_test northstar-v3_ko+en-en_testlong northstar-v3_ko+en-ko_test northstar-v3_ko+en-ko_testlong; do
  short=${ds#northstar-v3_ko+en-}
  args+=($P.yml $D/$ds.yml T3V3-B0P-$short ${P}_lid.yml $D/$ds.yml T3V3-lid-$short ${P}_lid_ctx0.yml $D/$ds.yml T3V3-ctx0-$short)
done
bash agent/as02/run.sh t3v3_main fast "${args[@]}"
