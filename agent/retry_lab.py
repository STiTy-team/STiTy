"""Second try for doubtful commits of a streaming run: decode the commit's own stretch of audio again, whole.
Needs the GPU to itself. usage: uv run --project core/components/transcription/cohere python agent/retry_lab.py RUN_DIR --out FILE [--below -0.2]
For each commit under the score limit: the original text, one greedy decode with more context, and 5 samples with their agreement.
"""
import argparse
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "agent"), str(ROOT / "core/components/transcription/cohere")]
import worker  # noqa: E402
from offline_cohere import load_span  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--below", type=float, default=-0.2)
ap.add_argument("--samples", type=int, default=5)
args = ap.parse_args()
data = ROOT.parent / "datasets/northstar-chaos"
m = worker.CohereModel("CohereLabs/cohere-transcribe-2.0", None)
torch = m.torch
torch.manual_seed(0)
OPEN = sorted(worker.LATIN_LANGUAGES | {"ar", "el", "ja", "ko", "zh"})


def sample(audio, lang, n):
    f = m.processor.feature_extractor(audio, sampling_rate=worker.SR, return_tensors="pt", return_attention_mask=True)
    out = m.model.generate(input_features=f.input_features.to(m.device, m.model.dtype), attention_mask=f.attention_mask.to(m.device),
                           decoder_input_ids=torch.tensor([m.prompt(lang)], device=m.device), do_sample=True, temperature=0.7,
                           num_return_sequences=n, max_new_tokens=int(len(audio) / worker.SR * worker.MAX_TOKENS_PER_SEC) + worker.MIN_NEW_TOKENS)
    return [m.tok.decode(s[len(m.prompt(lang)):], skip_special_tokens=True).strip() for s in out]


with args.out.open("w") as f, torch.no_grad():
    for item in map(json.loads, (args.run / "items.jsonl").open()):
        previous = 0.0
        for x in item["records"]:
            if x["type"] != "transcribed":
                continue
            start, end = max(0.0, previous - 1.5), x["decision_audio_sec"]
            previous = end
            if x.get("confidence") is None or x["confidence"] >= args.below:
                continue
            start = max(start, end - 25)
            audio = load_span(str(data / f"audio/{item['id']}.wav"), start, end - start)
            words, _, lang = m.hypothesis_in(audio, OPEN, [], False, 0.0, 2)
            scores = m.word_scores if words else []
            tokens = sum(n for _, n in scores)
            texts = sample(audio, lang, args.samples)
            pairs = [SequenceMatcher(None, a, b).ratio() for i, a in enumerate(texts) for b in texts[:i]]
            f.write(json.dumps({"id": item["id"], "start": start, "end": end, "first": x["original"], "first_score": x["confidence"],
                                "again": " ".join(w for w, _ in words), "again_lang": lang, "again_score": sum(s for s, _ in scores) / tokens if tokens else None,
                                "samples": texts, "agree": sum(pairs) / len(pairs)}, ensure_ascii=False) + "\n")
            f.flush()
