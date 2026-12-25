#!/usr/bin/env bash
# Pre-committed Exp 121B (SIMUL-CLAUSE-V2 + Wafer->Cohere hedged rotation) gated dev -> held-out rule:
#   DEV GATE:
#     1. Live ns_devlong WER <= 0.1145 (0.0000 delta).
#     2. Live ns_devlong audio-clock longyaal_ms <= 2,750 ms AND live longyaal_ca_ms <= 3,120 ms.
#     3. Live ns_devlong COMET >= 0.784.
#   HELD-OUT (once, numbers only):
#     - Held-out WER <= 0.2040, T3-EN LongYAAL <= 3,900 ms, T3-EN COMET >= 0.750.
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a; . ./.env; set +a

CFG=asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try09_uend_wafer_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec_espeak_cemit_s1

RT_DIR=$(STITY_BENCH_PACE=realtime bash agent/bench_local.sh "$CFG" northstar_ko+en-en_devlong RT-EXP121B-WAFER | tail -n 1)

python3 - "$RT_DIR" <<'PY'
import json, sys
from pathlib import Path
m = json.loads((Path(sys.argv[1]) / "summary.json").read_text())["metrics"]
print("EXP121B LIVE DEV:", {k: round(m[k], 4) for k in ("wer", "cer", "comet", "longyaal_ms", "longyaal_ca_ms") if k in m})
assert m["wer"] <= 0.1145, f"WER failed: {m['wer']}"
assert m["longyaal_ms"] <= 2750.0, f"Audio-clock delay failed: {m['longyaal_ms']}"
assert m["longyaal_ca_ms"] <= 3120.0, f"Live CA delay failed: {m['longyaal_ca_ms']}"
assert m["comet"] >= 0.784, f"COMET failed: {m['comet']}"
print("EXP121B DEV GATE PASSED! Running held-out T3-EN once (numbers only)...")
PY

T3_EN=$(STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar-v3_ko+en-en_testlong T3-EXP121B-en | tail -n 1)
python3 - "$T3_EN" <<'PY'
import json, sys
from pathlib import Path
m = json.loads((Path(sys.argv[1]) / "summary.json").read_text())["metrics"]
print("EXP121B HELDOUT T3-EN:", {k: round(m[k], 4) for k in ("wer", "cer", "comet", "longyaal_ms") if k in m})
PY
echo "DONE" > agent/logs/exp121b.done
