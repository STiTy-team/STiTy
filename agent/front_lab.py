"""Transcriber-only front-end screen: every turn decoded alone and after 10 s of what came before it.
usage: uv run --project core/components/transcription/cohere python agent/front_lab.py FRONT_DIR OUT.jsonl"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "agent"), str(ROOT / "core/components/transcription/cohere")]
import worker  # noqa: E402
from front_lab_dsp import SR, level, read_wav  # noqa: E402
from transformers import LogitsProcessor, LogitsProcessorList  # noqa: E402
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput  # noqa: E402

DATA = ROOT.parent / "datasets/northstar-chaos"
front, out_path = Path(sys.argv[1]), Path(sys.argv[2])
m = worker.CohereModel("CohereLabs/cohere-transcribe-2.0", None)
torch = m.torch
OPEN = sorted(worker.LATIN_LANGUAGES | {"ar", "el", "ja", "ko", "zh"})


class Average(LogitsProcessor):
    def __call__(self, ids, scores):
        return torch.log_softmax(scores.float(), -1).mean(0, keepdim=True).expand_as(scores).to(scores.dtype)


def views(raw, d):
    mix = lambda y, a: a * y + (1 - a) * raw
    return {
        "raw": raw, "wet8": d["dpdfnet8"], "wetg": d["gtcrn"],
        "mix50": mix(d["dpdfnet8"], .5), "mix75": mix(d["dpdfnet8"], .75), "mixg75": mix(d["gtcrn"], .75),
        "lev": level(raw, d["dpdfnet8"]), "mix50_lev": level(mix(d["dpdfnet8"], .5), d["dpdfnet8"]),
        "mix75_lev": level(mix(d["dpdfnet8"], .75), d["dpdfnet8"]), "boost_wet8": d["boosted_dpdfnet8"],
    }


def encode(audios):
    f = [m.processor.feature_extractor(a, sampling_rate=SR, return_tensors="pt", return_attention_mask=True) for a in audios]
    x = torch.cat([i.input_features for i in f]).to(m.device, m.model.dtype)
    mask = torch.cat([i.attention_mask for i in f]).to(m.device)
    e = m.model.model.encoder(x, attention_mask=mask)
    return e.last_hidden_state, e.attention_mask, mask


def language(h, em, mask):
    head = torch.tensor([m.prompt(None)[:-1]] * len(h), device=m.device)
    e = CohereAsrV2EncoderModelOutput(last_hidden_state=h, attention_mask=em)
    lp = torch.log_softmax(m.model(encoder_outputs=e, attention_mask=mask, decoder_input_ids=head).logits[:, -1].float(), -1)
    return lp[:, [m.prompt(c)[-1] for c in OPEN]]


def decode(h, em, mask, langs, seconds, average):
    n = len(m.prompt("en"))
    g = m.model.generate(
        encoder_outputs=CohereAsrV2EncoderModelOutput(last_hidden_state=h, attention_mask=em), attention_mask=mask,
        decoder_input_ids=torch.tensor([m.prompt(c) for c in langs], device=m.device), do_sample=False,
        max_new_tokens=int(seconds * worker.MAX_TOKENS_PER_SEC) + worker.MIN_NEW_TOKENS, return_dict_in_generate=True, output_scores=True,
        logits_processor=LogitsProcessorList([Average()] if average else []))
    lp = m.model.compute_transition_scores(g.sequences, g.scores, None, normalize_logits=True).float().cpu().numpy()
    res = []
    for ids, l in zip(g.sequences[:, n:].tolist(), lp):
        k = ids.index(m.eos) if m.eos in ids else len(ids)
        res.append((m.tok.decode(ids[:k], skip_special_tokens=True).strip(), float(np.mean(l[:k])) if k else None, m.eos in ids))
    return res


TWO = {"two_mix75": ("raw", "mix75"), "two_mix75_lev": ("lev", "mix75_lev"), "two_wet8_lev": ("lev", "wet8")}
turns = [json.loads(l) for l in open(DATA / "manifest.jsonl")]
cache = {}
with out_path.open("w") as f, torch.no_grad():
    for t in turns:
        g = t["group"]
        if g not in cache:
            cache = {g: (read_wav(DATA / f"audio/{g}.wav"), {n: np.load(front / f"{g}.{n}.npy").astype(np.float32) for n in ("dpdfnet8", "gtcrn", "boosted_dpdfnet8")})}
        raw, d = cache[g]
        for context in (0, 10):
            a, b = int(max(0, t["offset"] - 0.2 - context) * SR), int((t["offset"] + t["duration"] + 0.3) * SR)
            v = views(raw[a:b], {k: y[a:b] for k, y in d.items()})
            names, seconds, row = list(v), (b - a) / SR, {}
            h, em, mask, lp = [], [], [], []
            for i in range(0, len(names), 2):
                e = encode([v[k] for k in names[i:i + 2]])
                lp.append(language(*e))
                for part, whole in zip(e, (h, em, mask)):
                    whole.append(part)
            h, em, mask, lp = map(torch.cat, (h, em, mask, lp))
            for i in range(0, len(names), 5):
                s = slice(i, i + 5)
                langs = [OPEN[j] for j in lp[s].argmax(-1).tolist()]
                for k, r, c in zip(names[s], decode(h[s], em[s], mask[s], langs, seconds, False), langs):
                    row[k] = [*r, c]
            for k, pair in TWO.items():
                idx = [names.index(p) for p in pair]
                c = OPEN[int(lp[idx].mean(0).argmax())]
                row[k] = [*decode(h[idx], em[idx], mask[idx], [c, c], seconds, True)[0], c]
            f.write(json.dumps({"id": t["id"], "context": context, "out": row}, ensure_ascii=False) + "\n")
            f.flush()
