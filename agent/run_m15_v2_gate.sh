#!/usr/bin/env bash
# M15 gate, written before the run. M12 pointed production.{cloud,hybrid,local}.yml at *_v2_7layer configs
# that had no bench run. Live ns_devlong, v1 and v2 the same day, one run each.
# RULE: v2 stays in production only if, against same-day v1: WER and COMET are not clearly worse (paired 95% CI)
# and longyaal_ca_ms rises by at most 100 ms. Otherwise that profile goes back to v1.
# hybrid gets the same added settings as cloud and follows the cloud verdict; it is not measured itself.
set -euo pipefail
umask 022
cd /home/hyoungjoojin/Desktop/projects/skkai/STiTy
set -a; . ./.env; set +a
rm -f agent/logs/m15_gate.done
D=northstar_ko+en-en_devlong
run() { STITY_BENCH_PACE=realtime bash agent/bench_local.sh "$1" $D "$2" | tail -n 1 > "agent/logs/m15_$2.path"; }
run asr.cohere-2b+mt.hy-mt2-1.8b_prod_local_dual_triton_fp8_fm2_mid20_eol03 RT-M15-LOCAL-V1
run asr.cohere-2b+mt.hy-mt2-1.8b_prod_local_v2_7layer RT-M15-LOCAL-V2
run asr.cohere-2b+mt.deepseek-v4.1-flash_prod_cloud_bf16_fm2_ctx2_mid20_eol03_lcut_bictx RT-M15-CLOUD-V1
run asr.cohere-2b+mt.deepseek-v4.1-flash_prod_cloud_v2_7layer RT-M15-CLOUD-V2
for p in LOCAL CLOUD; do
  a=$(cat agent/logs/m15_RT-M15-$p-V1.path); b=$(cat agent/logs/m15_RT-M15-$p-V2.path)
  python3 -I agent/rt_compare.py "$a" "$b" || true
  python3 -I agent/compare.py "$a" "$b" --json "agent/logs/m15_$p.json" || true
done > agent/logs/m15_gate.txt 2>&1
uv run --project bench --no-sync python agent/spend.py --budget-usd 5.00 >> agent/logs/m15_gate.txt
echo DONE > agent/logs/m15_gate.done
