"""Early pieces in the wrong direction: record the recognizer once, then replay the server's translation workers on it.

record: m29_line_language.py record OUT.jsonl WAV...          real recognizer through the server's own transcription stage
replay: m29_line_language.py replay REC.jsonl CACHE.json OUT.jsonl heard|text [key=value ...]   real RevisingTranslationProcessor per
        target language on a virtual clock (busy time of recognizer and translator as measured), local translator, no paid calls
Run with PYTHONPATH=server:. STITY_STITY__PIPELINE=<pipeline>.
"""
import asyncio, dataclasses, json, sys, time, wave
from pathlib import Path

import numpy as np
from app.config import load_config
from app.models.audio import CHUNK_MS
from core.components.registry import Partial, Transcribed, Translated
from core.pipeline import RunsPer, build_processor, stages_of
from core.utils import langs, stream
from core.utils.audio import SAMPLING_RATE, MultiChannelAudio

HOME, PEER = "ko", "en"


async def record(out: Path, wavs: list[str]) -> None:
    cfg = load_config()
    processor = await build_processor(cfg, next(s for s in stages_of(cfg) if s.runs_per == RunsPer.ROOM))
    pcm = b""
    for f in wavs:
        with wave.open(f) as w:
            assert (w.getframerate(), w.getnchannels()) == (16000, 1)
            pcm += w.readframes(w.getnframes()) + bytes(32000)
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    n = SAMPLING_RATE * CHUNK_MS // 1000
    stream.start_clock()
    processor.start(languages=[HOME, PEER])
    tr, free = processor.parts["transcription"], 0.0
    with open(out, "w") as f:
        def write(records, at):
            for r in records:
                if isinstance(r, (Partial, Transcribed)):
                    f.write(json.dumps({"at": round(at, 3), "kind": type(r).__name__, "heard": tr.word_language_heard(), "word_languages": tr.confirmed_languages, **dataclasses.asdict(r)}, ensure_ascii=False) + "\n")
            f.flush()
        for i in range(0, len(x) - n + 1, n):
            end, t = (i + n) / SAMPLING_RATE, time.perf_counter()
            records = await processor.process(MultiChannelAudio(channels=("m",), samples=x[None, i:i + n], start=i / SAMPLING_RATE))
            free = max(free, end) + time.perf_counter() - t
            write(records, free)
            if i // n % 300 == 0: print(f"{end:.0f}s behind {free - end:.2f}", flush=True)
        write(await processor.finish(), free)
    await processor.close()


class CachedTranslator:
    degraded = False

    def __init__(self, inner, path: Path):
        self.inner, self.path, self.spent = inner, path, 0.0
        self.cache = json.loads(path.read_text()) if path.exists() else {}

    async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
        key = json.dumps([text, target_lang, source_lang, context, prefix], ensure_ascii=False)
        if key not in self.cache:
            t = time.perf_counter()
            got = await self.inner.translate(text, target_lang, source_lang, context=context, prefix=prefix)
            self.cache[key] = [*got, time.perf_counter() - t]
        self.spent += self.cache[key][2]
        return tuple(self.cache[key][:2])


def load(path):
    kinds, line, events = {"Partial": Partial, "Transcribed": Transcribed}, 1, []
    for raw in open(path):
        d = json.loads(raw); at, kind = d.pop("at"), kinds[d.pop("kind")]
        extra = {k: d.pop(k) for k in ("heard", "word_languages")}
        events.append((at, line, kind(**{k: v for k, v in d.items() if k in {f.name for f in dataclasses.fields(kind)}}), extra))
        line += kind is Transcribed
    return events


def relabel(events, mode, cfg):
    from core.components.transcription import transcribers
    part = cfg.stity.resolved["parts"]["transcription"]
    tr = transcribers.get(part["name"])({**part["kwargs"], "partial_language_from_text": mode == "text"}, cfg=cfg)
    tr.start(languages=[HOME, PEER])
    tr.word_language_heard = lambda: tr.recorded_heard
    out = []
    for at, line, r, extra in events:
        if isinstance(r, Partial):
            tr.confirmed, tr.pending, tr.confirmed_languages, tr.heard_language, tr.recorded_heard = r.confirmed, r.pending, extra["word_languages"], r.language, extra["heard"]
            r = dataclasses.replace(r, language=tr._partial_language())
        out.append((at, line, r))
    return out


async def replay(rec: Path, cache: Path, out: Path, mode: str, overrides: dict) -> None:
    cfg = load_config()
    stage = next(s for s in stages_of(cfg) if s.runs_per == RunsPer.TARGET_LANG)
    events, translator, pieces = relabel(load(rec), mode, cfg), None, []
    for target in (PEER, HOME):
        processor = await build_processor(cfg, stage)
        processor.settings = {**processor.settings, **overrides}
        translator = CachedTranslator(translator.inner if translator else processor.parts["translation"], cache)
        processor.start(languages=[HOME, PEER], target_lang=target)
        processor.parts["translation"] = translator
        free = 0.0
        for i, (at, line, r) in enumerate(events):
            free = max(free, at)
            if isinstance(r, Partial) and r.text.strip():
                if any(n == line and a <= free and isinstance(x, Partial) for a, n, x in events[i + 1 : i + 60]): continue
            if target not in langs.pick_targets(r.language, lang=HOME, target_lang=PEER):
                processor.skip(r); continue
            before = translator.spent
            made = await processor.process(r)
            free += translator.spent - before
            pieces += [dict(at=round(free, 3), line=line, target=target, final=isinstance(r, Transcribed), language=y.language, reason=y.commit_reason, original=y.original, translation=y.translation, draft_of=r.text if isinstance(r, Partial) else "")
                       for y in made if isinstance(y, Translated)]
        cache.write_text(json.dumps(translator.cache, ensure_ascii=False))
    with open(out, "w") as f:
        for p in sorted(pieces, key=lambda p: p["at"]): f.write(json.dumps(p, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "record": asyncio.run(record(Path(sys.argv[2]), sys.argv[3:]))
    else:
        args = sys.argv[6:]
        overrides = {k: json.loads(v) for k, v in (a.split("=", 1) for a in args)}
        asyncio.run(replay(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5], overrides))
