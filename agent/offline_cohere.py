"""Offline Cohere decodes and an instrumented streaming replay of the same item spans (AS-01).

usage (Cohere env):
  uv run --project core/components/transcription/cohere python agent/offline_cohere.py \
      RUN_DIR --ids agent/splits_northstar.json:dev_ids --out agent/as01/offline.jsonl \
      [--model CohereLabs/cohere-transcribe-2.0-nano]

Per item it writes:
  offline_unk / offline_lang: one decode of the whole item span, prompt <|unklang|> (what the
    streaming run uses when ko and en are both configured) and the item's own language,
    with word timestamps (seconds from item start) when alignment works;
  offline_vad: the same <|unklang|> decode from 0.3 s before the run's first VAD speech start
    (Nano can return nothing for a span that opens with seconds of silence);
  replay: the worker's LocalAgreementStream fed the same audio in 200 ms chunks plus 4 s of
    silence, closed and restarted at the bench run's VAD flush times, with every step logged
    (agreed words, endpoint firing, trims, hard cuts, [DEGENERATE] drops).
Audio is read only for the ids given; the run's items.jsonl supplies span and language.
"""
import argparse
import contextlib
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core/components/transcription/cohere"))
import worker  # noqa: E402

SR = worker.SR
CHUNK = int(0.2 * SR)
TRAILING = int(4.0 * SR)
POLICY = dict(hop=1.0, poll=0.1, window=20.0, keep=6.0, agreement=2, endpoint_silence=0.6)


def load_span(path: str, offset: float, duration: float) -> np.ndarray:
    with wave.open(path) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        start = int(round(offset * SR))
        w.setpos(start)
        raw = w.readframes(int(round(duration * SR)))
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    return pcm.astype(np.float32) / 32768.0


def merged(units, model) -> list[str]:
    out: list[str] = []
    for text, ids in units:
        if out and ids and not model.starts_word(ids[0]):
            out[-1] += text
        else:
            out.append(text)
    return out


def offline(model, audio: np.ndarray, lang: str | None, start: float = 0.0) -> dict:
    audio = audio[int(start * SR) :]
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        units, alignment = model.hypothesis(audio, model.prompt(lang), True)
    words = merged(units, model)
    times = None
    if words and alignment is not None:
        timed = [k for k, w in enumerate(words) if any(c.isalnum() for c in w)]
        spans = model.align([words[k] for k in timed], alignment, lang) if timed else None
        if spans is not None:
            by = dict(zip(timed, spans))
            times = [[float(v) + start for v in by[k]] if k in by else None for k in range(len(words))]
    return {"words": words, "times": times, "start": start,
            "degenerate": "[DEGENERATE]" in err.getvalue()}


class Traced(worker.LocalAgreementStream):
    def __init__(self, *a, log: list, base: float, **kw):
        super().__init__(*a, **kw)
        self.log, self.base = log, base

    def _sec(self, t: int) -> float:
        return round(self.base + t / SR, 3)

    def _step(self, t: int, last: bool) -> None:
        before = len(self.final)
        cut_before = self.cut
        hard = (t - self.cut) / SR > self.hard_window
        window = self._window(t)
        endpoint = not last and self._at_endpoint(window)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            super()._step(t, last)
        new = merged(self.final[before:], self.model) if self.final[before:] else []
        self.log.append({
            "ev": "step", "t": self._sec(t), "last": last, "endpoint": bool(endpoint), "hard_cut": bool(hard),
            "window_s": round(len(window) / SR, 2), "new_final": [u[0] for u in self.final[before:]],
            "new_words": new, "partial": [u[0] for u in self.partial],
            "trimmed": bool(self.cut != cut_before and not hard), "hard": bool(hard),
            "degenerate": err.getvalue().count("[DEGENERATE]"),
        })

    def _hard_cut(self, t: int) -> None:
        n = len(self.final)
        super()._hard_cut(t)
        self.log.append({"ev": "hard_cut", "t": self._sec(t), "words": [u[0] for u in self.final[n:]]})


def replay(model, audio: np.ndarray, flushes: list[float]) -> dict:
    log: list = []
    pcm = np.concatenate([audio, np.zeros(TRAILING, np.float32)])
    pending_flush = sorted(flushes)
    stream, base, fed, finals = None, 0.0, 0, []
    for start in range(0, len(pcm), CHUNK):
        chunk = pcm[start : start + CHUNK]
        if stream is None:
            base = start / SR
            stream = Traced(model, None, log=log, base=base, **POLICY)
            log.append({"ev": "open", "t": round(base, 3)})
        finals.append(stream.feed(chunk))
        fed = start + len(chunk)
        while pending_flush and pending_flush[0] <= fed / SR + 1e-6:
            pending_flush.pop(0)
            finals.append(stream.close())
            log.append({"ev": "flush", "t": round(fed / SR, 3)})
            stream = None
    if stream is not None:
        finals.append(stream.close())
        log.append({"ev": "close", "t": round(fed / SR, 3)})
    text = " ".join(" ".join(f for f in finals if f).split())
    return {"text": text, "events": log}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ids", required=True, help="file.json:key")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-nano")
    args = ap.parse_args()
    path, key = args.ids.rsplit(":", 1)
    ids = set(json.loads(Path(path).read_text())[key])
    run = Path(args.run)
    rows = [json.loads(l) for l in (run / "items.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["id"] in ids]
    flushes: dict[str, list[float]] = {}
    for line in (run / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("type") == "timing" and e.get("tag") == "flush" and e.get("item") in ids:
            flushes.setdefault(e["item"], []).append(e["audio"])
    model = worker.CohereModel(args.model, None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()}
    with out.open("a") as f:
        for i, row in enumerate(rows):
            if row["id"] in done:
                continue
            audio = load_span(row["audio"], row["offset"], row["duration_sec"])
            speech = [r for r in row["records"] if r["type"] == "speech"]
            vad_start = max(0.0, round(speech[0]["started_at"] - 0.3, 2)) if speech else 0.0
            rec = {
                "id": row["id"], "src_lang": row["src_lang"], "duration_sec": row["duration_sec"],
                "offline_unk": offline(model, audio, None),
                "offline_lang": offline(model, audio, row["src_lang"]),
                "offline_vad": offline(model, audio, None, vad_start),
                "flushes": flushes.get(row["id"], []),
                "replay": replay(model, audio, flushes.get(row["id"], [])),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i + 1}/{len(rows)} {row['id']} unk={' '.join(rec['offline_unk']['words'])[:60]!r}", flush=True)


if __name__ == "__main__":
    main()
