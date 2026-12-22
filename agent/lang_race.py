"""Language race on northstar-chaos turns: one encoder pass, then a decode under every language at once.
Saves, per turn, the language detector's log-probabilities and each language's transcript with its token log-probability.

usage: uv run --project core/components/transcription/cohere python agent/lang_race.py --out FILE [--max-sec S]
--max-sec S also stores the detector's answer on only the first S seconds of the turn (how early can we know?)
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "agent"), str(ROOT / "core/components/transcription/cohere")]
import worker  # noqa: E402
from offline_cohere import load_span  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--early", type=float, nargs="*", default=[1.0, 2.0])
args = ap.parse_args()
data = ROOT.parent / "datasets/northstar-chaos"
rows = [json.loads(l) for l in (data / "manifest.jsonl").open()]
m = worker.CohereModel("CohereLabs/cohere-transcribe-2.0", None)
torch = m.torch
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput as Out  # noqa: E402

LANGS = sorted(m.known_languages)
PROMPTS = torch.tensor([m.prompt(lang) for lang in LANGS], device=m.device)


def encode(audio):
    f = m.processor.feature_extractor(audio, sampling_rate=worker.SR, return_tensors="pt", return_attention_mask=True)
    mask = f.attention_mask.to(m.device)
    return m.model.model.encoder(f.input_features.to(m.device, m.model.dtype), attention_mask=mask), mask


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def decode(enc, mask, prompts, sec):
    n = len(prompts)
    out = m.model.generate(
        encoder_outputs=Out(last_hidden_state=enc.last_hidden_state.expand(n, -1, -1),
                            attention_mask=None if enc.attention_mask is None else enc.attention_mask.expand(n, *enc.attention_mask.shape[1:])),
        attention_mask=mask.expand(n, *mask.shape[1:]), decoder_input_ids=prompts, do_sample=False, num_beams=1,
        max_new_tokens=int(sec * worker.MAX_TOKENS_PER_SEC) + worker.MIN_NEW_TOKENS,
        return_dict_in_generate=True, output_scores=True)
    scores = m.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True).float()
    result = []
    for seq, lp in zip(out.sequences[:, prompts.shape[1]:].tolist(), scores.tolist()):
        end = seq.index(m.eos) + 1 if m.eos in seq else len(seq)
        lp = [v for v in lp[:end] if v > -1e8]
        result.append({"text": m.tok.decode(seq[:end], skip_special_tokens=True).strip(), "logprob": round(sum(lp), 3), "tokens": len(lp)})
    return result


args.out.parent.mkdir(parents=True, exist_ok=True)
spent = {"encode": 0.0, "one language": 0.0, "all languages": 0.0}
with args.out.open("w") as f, torch.no_grad():
    for r in rows:
        audio = load_span(str(data / r["audio"]), r["offset"], r["duration"])
        t0 = clock()
        enc, mask = encode(audio)
        t1 = clock()
        lid = m.language_logprobs(Out(last_hidden_state=enc.last_hidden_state, attention_mask=enc.attention_mask), mask, LANGS)
        decode(enc, mask, PROMPTS[LANGS.index(r["src_lang"])][None], r["duration"])
        t2 = clock()
        race = dict(zip(LANGS, decode(enc, mask, PROMPTS, r["duration"])))
        t3 = clock()
        for k, v in zip(spent, (t1 - t0, t2 - t1, t3 - t2)):
            spent[k] += v
        early = {}
        for s in args.early:
            if r["duration"] > s:
                e, em = encode(audio[: int(s * worker.SR)])
                early[str(s)] = m.language_logprobs(Out(last_hidden_state=e.last_hidden_state, attention_mask=e.attention_mask), em, LANGS)
        f.write(json.dumps({"id": r["id"], "lang": r["src_lang"], "tags": r["tags"], "scene": r["scene"], "duration": r["duration"],
                            "ref": r["reference"]["transcript"], "lid": lid, "early": early, "race": race}, ensure_ascii=False) + "\n")
        f.flush()
print({k: f"{1000 * v / len(rows):.0f} ms per turn" for k, v in spent.items()}, "peak MiB", torch.cuda.max_memory_allocated() >> 20)
