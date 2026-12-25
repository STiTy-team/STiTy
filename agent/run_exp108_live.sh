#!/usr/bin/env bash
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a
. ./.env
set +a

# Merge / verification rule for Exp 107/108 live check:
# 1) _fharv (fast_bf16 + fast_harvest): live ns_devlong longyaal_ca_ms <= 3330ms, WER/CER/COMET parity,
#    and post-MT emit lag (t - translated_elapsed_sec) drops from ~102ms to <= 25ms.
# 2) _fastfp8_fb4bit (fast_fp8 + preloaded GPU Hy-MT2-1.8B 4-bit): fits cleanly in 6GB VRAM during
#    live 1x ns_devlong with 0 OOMs, 0 errors, peak GPU VRAM <= 5200MB, and competitive WER/COMET/delay.

FHARV="configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv.yml"
FP8FB="configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastfp8_mm15b2_fharv_fb4bit.yml"

echo "=== [1/2] Live ns_devlong: fast_bf16 + fast_harvest ==="
pkill -f "cohere/worker.py" || true
sleep 1
STITY_BENCH_PACE=realtime agent/bench_local.sh "$FHARV" configs/datasets/northstar_ko+en-en_devlong.yml

echo "=== [2/2] Live ns_devlong: fast_fp8 + fast_harvest + preloaded GPU Hy-MT2-1.8B 4-bit ==="
pkill -f "cohere/worker.py" || true
sleep 1
STITY_BENCH_PACE=realtime agent/bench_local.sh "$FP8FB" configs/datasets/northstar_ko+en-en_devlong.yml

pkill -f "cohere/worker.py" || true

uv run --project bench python -c "
import json
from statistics import mean, median
for label, cfg in [
    ('mainline_bf16', 'asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2'),
    ('bf16_fharv',    'asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv'),
    ('fp8_fb4bit',    'asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastfp8_mm15b2_fharv_fb4bit'),
]:
    d = f'bench/runs/northstar_ko+en-en_devlong/{cfg}'
    s = json.load(open(f'{d}/summary.json'))['scores']
    rows = [json.loads(l) for l in open(f'{d}/items.jsonl')]
    eg, eg_hit = [], []
    for r in rows:
        for x in r['records']:
            if x['type'] == 'translated' and (x.get('translation') or '').strip():
                te, ce, t = x.get('translated_elapsed_sec'), x.get('committed_elapsed_sec'), x.get('t')
                if None not in (te, ce, t):
                    eg.append(t - te)
                    if te - ce < 0.02:
                        eg_hit.append(t - te)
    print(f'{label:14s} WER={s[\"wer\"]:.4f} CER={s[\"cer\"]:.4f} COMET={s[\"comet\"]:.4f} CA={s[\"longyaal_ca_ms\"]:.0f}ms audio={s[\"longyaal_ms\"]:.0f}ms emit_lag={mean(eg)*1000:.1f}ms (cache_hit_lag={mean(eg_hit)*1000:.1f}ms) gpu={s.get(\"gpu_util_mean_pct\",0):.1f}% vram={s.get(\"gpu_mem_peak_mb\",0):.0f}MB')
"

echo "DONE" > /tmp/exp108_live.done
