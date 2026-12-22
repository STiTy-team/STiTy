"""Same dev spans as asr_lab.py, decoded offline by another recognizer (batched, item language given).

usage: uv run --project bench python agent/asr_lab_other.py --model Qwen/Qwen3-ASR-1.7B|openai/whisper-large-v3-turbo --key NAME
adds NAME to every row of agent/asrlab/{ns,v3}.jsonl
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "core/components/transcription/cohere"), str(ROOT / "agent")]
from offline_cohere import load_span  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--key", required=True)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--context-from", help="Qwen only: earlier spans' text under this key becomes the recognizer's context")
ap.add_argument("--context-spans", type=int, default=6)
args = ap.parse_args()
NAMES = {"ko": "Korean", "en": "English"}

if "Qwen" in args.model:
    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.from_pretrained(args.model, dtype=torch.float16, device_map="cuda:0",
                                          max_inference_batch_size=args.batch, max_new_tokens=512)

    loop = asyncio.new_event_loop()

    def decode(audio, lang, context):
        heard = model.transcribe([(a, 16000) for a in audio], context=context, language=[NAMES[lang]] * len(audio))
        return [r.text for r in (loop.run_until_complete(heard) if asyncio.iscoroutine(heard) else heard)]
else:
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=torch.float16).to("cuda").eval()

    def decode(audio, lang, context):
        x = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        ids = model.generate(x, language=NAMES[lang].lower(), task="transcribe", num_beams=2)
        return [t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True)]

for name, folder in (("ns", "northstar-260928"), ("v3", "northstar-v3")):
    data, path = ROOT.parent / "datasets" / folder, ROOT / f"agent/asrlab/{name}.jsonl"
    spans = {r["id"]: r for r in map(json.loads, (data / "manifest.jsonl").read_text().splitlines())}
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    began = time.time()
    order = {r["id"]: i for i, r in enumerate(rows)}

    def earlier(r):
        if not args.context_from:
            return ""
        i, group = order[r["id"]], spans[r["id"]]["group"]
        return " ".join(p[args.context_from] for p in rows[max(0, i - args.context_spans):i] if spans[p["id"]]["group"] == group)

    for lang in ("ko", "en"):
        todo = sorted((r for r in rows if r["lang"] == lang), key=lambda r: spans[r["id"]]["duration"])
        for i in range(0, len(todo), args.batch):
            part = todo[i:i + args.batch]
            heard = decode([load_span(str(data / spans[r["id"]]["audio"]), spans[r["id"]]["offset"], spans[r["id"]]["duration"]) for r in part], lang, [earlier(r) for r in part])
            for r, text in zip(part, heard):
                r[args.key] = text
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(name, len(rows), round(time.time() - began), "s", flush=True)
print("peak MiB", torch.cuda.max_memory_allocated() >> 20)
