#!/usr/bin/env bash
# Single held-out northstar-v3 verification for Exp 118 (SIMUL-CEMIT-S1 @ 210fee26).
# Numbers only — never inspect held-out text!
# Merge rule:
#   - Held-out WER <= 0.2045 (baseline 0.2038)
#   - Held-out en & ko LongYAAL faster than baseline (4,628 ms / 3,244 ms)
#   - Held-out COMET within <= 0.008 of baseline (en >= 0.741, ko >= 0.801)
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a; . ./.env; set +a

CFG=asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try1_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec_espeak_cemit_s1

T3_EN=$(STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar-v3_ko+en-en_testlong T3-CEMIT-S1-en | tail -n 1)
T3_KO=$(STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar-v3_ko+en-ko_testlong T3-CEMIT-S1-ko | tail -n 1)

python3 - "$T3_EN" "$T3_KO" <<'PY'
import json, sys
from pathlib import Path
for label, d in [("T3-EN", sys.argv[1]), ("T3-KO", sys.argv[2])]:
    m = json.loads((Path(d) / "summary.json").read_text())["metrics"]
    print(f"HELDOUT {label}:", {k: round(m[k], 4) for k in ("wer", "cer", "comet", "longyaal_ms") if k in m})
PY
echo "DONE" > agent/logs/exp118_t3.done
