#!/usr/bin/env bash
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a
. ./.env
set +a

# Merge / verification rule for Exp 115 SPEC-DECODE live check:
# Live ns_devlong: WER <= 0.1145, CER <= 0.0670, COMET >= 0.783, longyaal_ca_ms <= 3330ms,
# gpu_util_mean <= 0.15, and cache_hit_emit_lag <= 20ms.

SPEC_CFG="configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec.yml"

pkill -f "cohere/worker.py" || true
sleep 1
STITY_BENCH_PACE=realtime agent/bench_local.sh "$SPEC_CFG" configs/datasets/northstar_ko+en-en_devlong.yml
pkill -f "cohere/worker.py" || true

uv run --project bench python -c "
import json
from statistics import mean
for label, cfg in [
    ('bf16_mm15b2', 'asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2'),
    ('bf16_spec',   'asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec'),
]:
    d = f'bench/runs/northstar_ko+en-en_devlong/{cfg}'
    raw = json.load(open(f'{d}/summary.json'))
    m = raw.get('metrics') or raw.get('scores') or raw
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
    print(f'{label:12s} WER={m[\"wer\"]:.4f} CER={m[\"cer\"]:.4f} COMET={m.get(\"comet\",0):.4f} CA={m[\"longyaal_ca_ms\"]:.0f}ms audio={m[\"longyaal_ms\"]:.0f}ms tok_ca={m.get(\"token_emission_ca_ms\",0):.0f}ms hit_lag={mean(eg_hit)*1000:.1f}ms gpu={m.get(\"gpu_util_mean\",0)*100:.1f}% vram={m.get(\"gpu_peak_mib\",0)}MiB')
"
echo "DONE" > /tmp/exp115_live.done
