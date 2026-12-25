#!/usr/bin/env bash
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a
. ./.env
set +a

# Pre-committed gate & merge rule for Exp 116 (compiled fast_fp8 + spec + fharv + GPU Hy-MT2-1.8B fallback):
# Stage 1 (Dev + Live + Chaos):
#   - Live ns_devlong: WER <= 0.1160, CER <= 0.0675, COMET >= 0.778, CA <= 3400ms, gpu_peak_mib <= 5350
#   - Chaos devlong: status=ok, WER <= 0.16
# Stage 2 (Held-out northstar-v3, numbers only, run ONLY if Stage 1 passes):
#   - Held-out WER <= 0.2055 (within 0.0017 of bf16 mainline 0.2038, better than ledger 103 0.2062),
#     held-out ko/en COMET no worse than -0.010 vs bf16 mainline.

CFG="configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastfp8_mm15b2_fharv_spec_fb4bit.yml"
NAME="asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastfp8_mm15b2_fharv_spec_fb4bit"
BASE="asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2"

echo "=== [1/4] Live ns_devlong ==="
pkill -f "cohere/worker.py" || true
sleep 1
STITY_BENCH_PACE=realtime agent/bench_local.sh "$CFG" configs/datasets/northstar_ko+en-en_devlong.yml

echo "=== [2/4] Chaos devlong ==="
agent/bench_local.sh "$CFG" configs/datasets/northstar-chaos_ko+en-en_devlong.yml

echo "=== Stage 1 Gate Check ==="
uv run --project bench python -c "
import json, sys
s = json.load(open('bench/runs/northstar_ko+en-en_devlong/$NAME/summary.json'))
m = s.get('metrics') or s
print('LIVE ns_devlong:', {k: m.get(k) for k in ('wer','cer','comet','longyaal_ca_ms','longyaal_ms','gpu_util_mean','gpu_peak_mib')})
sc = json.load(open('bench/runs/northstar-chaos_ko+en-en_devlong/$NAME/summary.json'))
mc = sc.get('metrics') or sc
print('CHAOS devlong:', {k: mc.get(k) for k in ('wer','cer','comet','longyaal_ms')})
ok = (
    m['wer'] <= 0.1160 and m['cer'] <= 0.0675 and m.get('comet', 0) >= 0.778
    and m['longyaal_ca_ms'] <= 3400 and m.get('gpu_peak_mib', 9999) <= 5350
    and mc['wer'] <= 0.16
)
print('STAGE 1 PASS:', ok)
sys.exit(0 if ok else 2)
"

echo "=== [3/4] Held-out northstar-v3 ko+en-en_testlong (numbers only) ==="
agent/bench_local.sh "$CFG" configs/datasets/northstar-v3_ko+en-en_testlong.yml

echo "=== [4/4] Held-out northstar-v3 ko+en-ko_testlong (numbers only) ==="
agent/bench_local.sh "$CFG" configs/datasets/northstar-v3_ko+en-ko_testlong.yml

pkill -f "cohere/worker.py" || true

echo "=== FINAL NUMBERS COMPARISON (BF16 MAINLINE vs COMPILED-FP8+SPEC+FB4BIT) ==="
uv run --project bench python -c "
import json
for ds in [
    'northstar_ko+en-en_devlong',
    'northstar-chaos_ko+en-en_devlong',
    'northstar-v3_ko+en-en_testlong',
    'northstar-v3_ko+en-ko_testlong',
]:
    print(f'--- {ds} ---')
    for lbl, cfg in [('bf16_mm15b2', '$BASE'), ('fp8_spec_fb4', '$NAME')]:
        try:
            raw = json.load(open(f'bench/runs/{ds}/{cfg}/summary.json'))
            m = raw.get('metrics') or raw
            print(f'  {lbl:14s} WER={m.get(\"wer\",0):.4f} CER={m.get(\"cer\",0):.4f} COMET={m.get(\"comet\",0):.4f} CA={m.get(\"longyaal_ca_ms\",0):.0f}ms audio={m.get(\"longyaal_ms\",0):.0f}ms tok={m.get(\"token_emission_ms\",0):.0f}ms gpu={m.get(\"gpu_util_mean\",0)*100:.1f}% vram={m.get(\"gpu_peak_mib\",0)}MiB')
        except Exception as e:
            print(f'  {lbl:14s} ERR {e}')
"
echo "DONE" > /tmp/exp116_verify.done
