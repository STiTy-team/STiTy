#!/usr/bin/env bash
# Build northstar-v3: excerpts, sentence spans, offline decode (spoken-track choice), convert + align + verify.
set -euo pipefail
cd /home/hyoungjoojin/Desktop/skkai/STiTy
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
D=$STITY_DATA_ROOT/northstar-v3
cp agent/templates/convert.py "$D/convert.py"
[[ -f "$D/spans.jsonl" ]] ||
  bench/.venv/bin/python -I "$D/convert.py" --name northstar-v3 --spans
uv run --project core/components/transcription/cohere python -u agent/ds01/decode_spans.py "$D/spans.jsonl" "$D/decode.jsonl"
bench/.venv/bin/python -I "$D/convert.py" --name northstar-v3 ${NOALIGN:+--no-align} || echo "CONVERT_OR_VERIFY_FAILED"
touch agent/ds01/build.done
