"""Offline Cohere decode (open language prompt) of each span in a spans.jsonl; resumable.

usage (Cohere env):
  uv run --project core/components/transcription/cohere python agent/ds01/decode_spans.py SPANS OUT [--ids a,b]
Writes {id, text} per span. Used to tell which human subtitle track is the spoken one, and for the
subtitle/audio sync check (the text is never a reference).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import offline_cohere as oc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("spans", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--ids")
args = ap.parse_args()
spans = [json.loads(line) for line in args.spans.read_text().splitlines() if line.strip()]
if args.ids:
    keep = set(args.ids.split(","))
    spans = [s for s in spans if s["id"] in keep]
done = set()
if args.out.exists():
    done = {json.loads(line)["id"] for line in args.out.read_text().splitlines() if line.strip()}
model = oc.worker.CohereModel("CohereLabs/cohere-transcribe-2.0-nano", None)
with args.out.open("a") as f:
    for k, s in enumerate(spans):
        if s["id"] in done:
            continue
        audio = oc.load_span(s["audio"], s["offset"], s["duration"])
        units, _ = model.hypothesis(audio, model.prompt(None), False)
        text = " ".join(oc.merged(units, model))
        f.write(json.dumps({"id": s["id"], "text": text}, ensure_ascii=False) + "\n")
        f.flush()
        if k % 50 == 0:
            print(f"{k + 1}/{len(spans)}", flush=True)
print("done", flush=True)
