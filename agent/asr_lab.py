"""Offline Cohere 2.0 decodes of dev sentence spans: transcript mode x beam, plus the 5-best list. One encoder pass per span.

usage: uv run --project core/components/transcription/cohere python agent/asr_lab.py --set ns|v3 --out FILE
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
ap.add_argument("--set", choices=["ns", "v3"], required=True)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
data = ROOT.parent / "datasets" / {"ns": "northstar-260928", "v3": "northstar-v3"}[args.set]
if args.set == "ns":
    keep = set(json.loads((ROOT / "agent/splits_northstar.json").read_text())["dev_ids"])
    wanted = lambda r: r["id"] in keep
else:
    wanted = lambda r: r["id"].rsplit("_", 1)[0] in ("8oL03cm1kMc", "Ux-TMWnmntM")
rows = [r for r in map(json.loads, (data / "manifest.jsonl").read_text().splitlines()) if wanted(r)]
print(len(rows), sorted(rows[0]), flush=True)

from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput  # noqa: E402

m = worker.CohereModel("CohereLabs/cohere-transcribe-2.0", None)
torch = m.torch


def decode(encoded, mask, lang, mode, beams, n, seconds):
    prompt = m.prompt(lang)
    prompt[4] = m.tok.convert_tokens_to_ids(f"<|{mode}|>")
    assert prompt[4] != m.tok.unk_token_id, mode
    out = m.model.generate(encoder_outputs=encoded, attention_mask=mask,
                           decoder_input_ids=torch.tensor([prompt], device=m.device), do_sample=False,
                           num_beams=beams, num_return_sequences=n,
                           max_new_tokens=int(seconds * worker.MAX_TOKENS_PER_SEC) + worker.MIN_NEW_TOKENS)
    return [m.tok.decode(s[len(prompt):], skip_special_tokens=True).strip() for s in out]


args.out.parent.mkdir(parents=True, exist_ok=True)
began = time.time()
with args.out.open("w") as f, torch.no_grad():
    for r in rows:
        audio = load_span(str(data / r["audio"]) if not r["audio"].startswith("/") else r["audio"],
                          r.get("offset") or 0.0, r["duration_sec"] if "duration_sec" in r else r["duration"])
        feats = m.processor.feature_extractor(audio, sampling_rate=worker.SR, return_tensors="pt", return_attention_mask=True)
        mask = feats.attention_mask.to(m.device)
        state = m.model.model.encoder(feats.input_features.to(m.device, m.model.dtype), attention_mask=mask)
        encode = lambda: CohereAsrV2EncoderModelOutput(last_hidden_state=state.last_hidden_state, attention_mask=state.attention_mask)
        lang, sec = r.get("src_lang") or r.get("lang"), len(audio) / worker.SR
        nbest = decode(encode(), mask, lang, "verbatim", 5, 5, sec)
        rec = {"id": r["id"], "lang": lang, "verbatim-b2": decode(encode(), mask, lang, "verbatim", 2, 1, sec)[0],
               "verbatim-b5": nbest[0], "nbest": nbest,
               "clean-b2": decode(encode(), mask, lang, "clean", 2, 1, sec)[0]}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
print("done", len(rows), round(time.time() - began), "s", flush=True)
