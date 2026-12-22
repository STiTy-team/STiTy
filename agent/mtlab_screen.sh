#!/usr/bin/env bash
# usage: agent/mtlab_screen.sh <file with "name|--set args"> : every variant x 4 dev runs, 8 jobs at a time, then one COMET pass
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
runs="1222-032059-DSREV-PFX-v3_devlong-fast:en 1222-035518-DSREV-PFX-v3_ko_devlong-fast:ko 1222-094346-DSREV-PFX-ns_dev-fast:en 1222-094831-DSREV-PFX-ns_kodev-fast:ko"
while IFS='|' read -r name sets; do
  for r in $runs; do printf '%s\0' "uv run --project bench python agent/mt_lab.py translate --run agent/runs/${r%:*} --target ${r#*:} --name $name --parallel 6 $sets 2>&1 | grep -E '^\{|Error|budget' | tail -2"; done
done < "$1" | xargs -0 -P 8 -I{} bash -c '{}'
names=$(cut -d'|' -f1 "$1"); dirs=$(for n in $names ${EXTRA:-}; do ls -d agent/mtlab/$n/*; done)
uv run --project bench/metrics/comet python agent/mt_lab.py score $dirs 2>&1 | grep n=
for n in $names; do for r in $runs; do echo "$n ${r%:*} $(python3 -I agent/mt_lab.py compare agent/mtlab/asr-base/${r%:*} agent/mtlab/$n/${r%:*} 2>/dev/null | head -1)"; done; done
