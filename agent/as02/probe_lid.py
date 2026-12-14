"""AS-02 probe: does Cohere Nano carry a language signal we can use without the item label?

usage (Cohere env):
  uv run --project core/components/transcription/cohere python agent/as02/probe_lid.py \
      RUN_DIR --ids agent/splits_northstar.json:dev_ids --langs ko,en --out agent/as02/probe_dev.jsonl

Per item (whole span, offline): the decoder's distribution over language tokens at the language slot
of the prompt (the language the model would pick), and one greedy decode per prompt language
(unklang and each configured language) with its token log-probabilities (sum and mean).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core/components/transcription/cohere"))
sys.path.insert(0, str(ROOT / "agent"))
import worker  # noqa: E402
from offline_cohere import load_span  # noqa: E402

SR = worker.SR


def lang_tokens(tok):
    out = {}
    for t in tok.get_vocab():
        if t.startswith("<|") and t.endswith("|>") and 2 <= len(t) - 4 <= 3 and t[2:-2].isalpha() and t[2:-2].islower():
            out[t[2:-2]] = tok.convert_tokens_to_ids(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--langs", default="ko,en")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-nano")
    a = ap.parse_args()
    path, key = a.ids.rsplit(":", 1)
    ids = set(json.loads(Path(path).read_text())[key])
    rows = [json.loads(l) for l in (Path(a.run) / "items.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["id"] in ids]
    m = worker.CohereModel(a.model, None)
    torch = m.torch
    ltoks = lang_tokens(m.tok)
    print("language tokens:", len(ltoks), sorted(ltoks)[:60], flush=True)
    langs = a.langs.split(",")
    with open(a.out, "w") as f:
        for r in rows:
            audio = load_span(r["audio"], r["offset"], r["duration_sec"])
            feats = m.processor.feature_extractor(audio, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
            x = feats.input_features.to(m.device, m.model.dtype)
            mask = feats.attention_mask.to(m.device)
            prompt = m.prompt(None)
            with torch.no_grad():
                out = m.model(input_features=x, attention_mask=mask,
                              decoder_input_ids=torch.tensor([prompt[:-1]], device=m.device))
            logits = out.logits[0, -1].float()
            lp = torch.log_softmax(logits, -1)
            all_l = {k: float(lp[v]) for k, v in ltoks.items()}
            top = sorted(all_l.items(), key=lambda kv: -kv[1])[:5]
            conf = {k: all_l.get(k) for k in langs}
            dec = {}
            for lang in [None] + langs:
                p = m.prompt(lang)
                g = m.model.generate(input_features=x, attention_mask=mask,
                                     decoder_input_ids=torch.tensor([p], device=m.device), do_sample=False,
                                     max_new_tokens=int(len(audio) / SR * 15) + 16,
                                     return_dict_in_generate=True, output_scores=True)
                seq = g.sequences[0, len(p):].tolist()
                lps = [float(torch.log_softmax(s[0].float(), -1)[t]) for s, t in zip(g.scores, seq)]
                words = [w for w, _ in m.words(seq)]
                dec[lang or "unk"] = {"text": " ".join(words), "sum_lp": sum(lps), "mean_lp": sum(lps) / max(len(lps), 1), "n": len(lps)}
            rec = {"id": r["id"], "src_lang": r["src_lang"], "lid_top": top, "lid_conf": conf, "dec": dec}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(r["id"], r["src_lang"], top[:3], {k: (round(v["mean_lp"], 3), v["text"][:40]) for k, v in dec.items()}, flush=True)


if __name__ == "__main__":
    main()
