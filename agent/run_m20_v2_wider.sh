#!/usr/bin/env bash
# M20, written before the run. M15 passed v2 on ns_devlong only. Same comparison on noisy (chaos) and
# YouTube (v3 dev) recordings, plus hybrid, which M15 did not run. Fast pace: text, WER, COMET, not delay.
# RULE: a profile goes back to v1 if v2 is clearly worse (paired 95% CI) in WER or COMET on either set.
# Hybrid (live, ns_devlong) must finish without errors within 6,141 MiB, WER and COMET not clearly worse than M15 cloud v1.
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a; . ./.env; set +a
rm -f agent/logs/m20.done; : > agent/logs/m20.txt
C1=asr.cohere-2b+mt.deepseek-v4.1-flash_prod_cloud_bf16_fm2_ctx2_mid20_eol03_lcut_bictx
C2=asr.cohere-2b+mt.deepseek-v4.1-flash_prod_cloud_v2_7layer
L1=asr.cohere-2b+mt.hy-mt2-1.8b_prod_local_dual_triton_fp8_fm2_mid20_eol03
L2=asr.cohere-2b+mt.hy-mt2-1.8b_prod_local_v2_7layer
H2=asr.cohere-2b+mt.deepseek-v4.1-flash_prod_hybrid_v2_7layer
run() { STITY_BENCH_PACE=$4 bash agent/bench_local.sh "$1" "$2" "$3" | tail -n 1; }
pair() {
  a=$(run "$1" "$3" "M20-$4-V1" fast); b=$(run "$2" "$3" "M20-$4-V2" fast)
  { echo "#### $4 $a $b"; python3 -I agent/rt_compare.py "$a" "$b" || true
    python3 -I agent/compare.py "$a" "$b" | python3 -I -c "import json,sys;[print(k,round(v['delta'],4),v['ci95'],v['verdict'],'n',v['n']) for k,v in json.load(sys.stdin)['metrics'].items()]"; } >> agent/logs/m20.txt 2>&1
}
for d in "chaos northstar-chaos_ko+en-en_devlong" "v3 northstar-v3_ko+en-en_devlong"; do
  set -- $d
  pair $L1 $L2 "$2" "LOCAL-$1"; pair $C1 $C2 "$2" "CLOUD-$1"
done
base=$(cat agent/logs/m15_RT-M15-CLOUD-V1.path); h=$(run $H2 northstar_ko+en-en_devlong RT-M20-HYBRID-V2 realtime)
{ echo "#### HYBRID $h"; python3 -I agent/rt_compare.py "$base" "$h" || true
  python3 -I agent/compare.py "$base" "$h" | python3 -I -c "import json,sys;[print(k,round(v['delta'],4),v['ci95'],v['verdict']) for k,v in json.load(sys.stdin)['metrics'].items()]"
  python3 -I -c "import json,sys;print({k:v for k,v in json.load(open(sys.argv[1]+'/summary.json'))['metrics'].items() if 'gpu' in k})" "$h"; } >> agent/logs/m20.txt 2>&1
uv run --project bench --no-sync python agent/spend.py --budget-usd 5.00 >> agent/logs/m20.txt
echo DONE > agent/logs/m20.done
