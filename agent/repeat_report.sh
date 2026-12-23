#!/usr/bin/env bash
# Mainline against combined candidate over two held-out runs each (numbers only).
cd "$(git rev-parse --show-toplevel)"
run_of() { ls -d agent/runs/*-"$1"-en-fast | tail -1; }
python3 -I - <<'P'
import json,glob
for v in("T3-OLD","T3-NEW","T3-U25","T3R-U25","T3-DPTRY","T3-COMBO","T3R-COMBO"):
    for p in sorted(glob.glob(f"agent/runs/*-{v}-en-fast")):
        m=json.load(open(p+"/summary.json"))["metrics"]; print(f"{v:10s} longyaal {m['longyaal_ms']:.0f}  comet {m['comet']:.4f}  wer {m['wer']:.4f}")
P
for b in T3-U25 T3R-U25; do for c in T3-COMBO T3R-COMBO; do
  echo "== $b -> $c"
  python3 -I agent/compare.py "$(run_of $b)" "$(run_of $c)" | python3 -I -c "import json,sys; v=json.load(sys.stdin)['metrics']['comet']; print('  comet',round(v['delta'],4),v['ci95'],v['verdict'])"
  python3 -I agent/emission_time.py "$(run_of $b)" "$(run_of $c)" | grep -E 'UTWFB|hawZX'
done; done
echo "== noise: mainline -> mainline repeat"
python3 -I agent/emission_time.py "$(run_of T3-U25)" "$(run_of T3R-U25)" | grep -E 'UTWFB|hawZX'
python3 -I agent/spend.py --budget-usd 5 --since 2026-12-22T15:00 | tail -1
