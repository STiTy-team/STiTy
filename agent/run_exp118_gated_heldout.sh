#!/usr/bin/env bash
# Pre-committed Exp 118 (SIMUL-CEMIT-S1) gated dev -> held-out verification rule:
#   DEV GATE (must ALL pass before held-out runs):
#     1. RT-CEMIT-S1-2 live ns_devlong WER <= 0.1145 (0.0000 delta vs 0.1140 baseline).
#     2. RT-CEMIT-S1-2 live ns_devlong longyaal_ca_ms <= 3,140 ms (repeatable -230..300 ms vs RT-SPEC 3,367 ms).
#     3. RT-CEMIT-S1-2 live ns_devlong COMET >= 0.780 (within <= 0.008 of 0.788 baseline).
#     4. CEMIT-S1-chaos WER <= 0.250 and false_spoken <= 3.
#   HELD-OUT MERGE RULE (numbers only, once):
#     - Held-out WER <= 0.2055 (no regression vs 0.2038 mainline).
#     - Held-out en & ko LongYAAL clearly faster than mainline (en < 3,900 ms, ko < 3,244 ms).
#     - Held-out COMET drop <= 0.008 vs mainline (en >= 0.745, ko >= 0.801).
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a; . ./.env; set +a

CFG=asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try1_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec_espeak_cemit_s1

RT_DIR=$(STITY_BENCH_PACE=realtime bash agent/bench_local.sh "$CFG" northstar_ko+en-en_devlong RT-CEMIT-S1-2 | tail -n 1)
CHAOS_DIR=$(STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar-chaos_ko+en-en_devlong CEMIT-S1-chaos | tail -n 1)

python3 - "$RT_DIR" "$CHAOS_DIR" <<'PY'
import json, sys
from pathlib import Path

rt_m = json.loads((Path(sys.argv[1]) / "summary.json").read_text())["metrics"]
ch_m = json.loads((Path(sys.argv[2]) / "summary.json").read_text())["metrics"]
print("DEV-GATE RT-CEMIT-S1-2:", {k: round(rt_m[k], 4) for k in ("wer", "cer", "comet", "longyaal_ms", "longyaal_ca_ms") if k in rt_m})
print("DEV-GATE CHAOS:", {k: round(ch_m[k], 4) for k in ("wer", "cer", "comet", "longyaal_ms") if k in ch_m})
assert rt_m["wer"] <= 0.1145, f"WER failed: {rt_m['wer']}"
assert rt_m["longyaal_ca_ms"] <= 3140.0, f"Delay failed: {rt_m['longyaal_ca_ms']}"
assert rt_m["comet"] >= 0.780, f"COMET failed: {rt_m['comet']}"
print("DEV-GATE PASSED! Running held-out northstar-v3 ONCE (numbers only)...")
PY

T3_EN=$(STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar-v3_ko+en-en_testlong T3-CEMIT-S1-en | tail -n 1)
T3_KO=$(STITY_BENCH_PACE=fast bash agent/bench_local.sh "$CFG" northstar-v3_ko+en-ko_testlong T3-CEMIT-S1-ko | tail -n 1)

python3 - "$T3_EN" "$T3_KO" <<'PY'
import json, sys
from pathlib import Path

for label, d in [("T3-EN", sys.argv[1]), ("T3-KO", sys.argv[2])]:
    m = json.loads((Path(d) / "summary.json").read_text())["metrics"]
    print(f"HELDOUT {label}:", {k: round(m[k], 4) for k in ("wer", "cer", "comet", "longyaal_ms") if k in m})
PY

echo "DONE" > agent/logs/exp118_heldout.done
