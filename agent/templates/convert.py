#!/usr/bin/env python3
"""YouTube recordings -> the bench dataset contract (datasets repo layout).

Lives at $STITY_DATA_ROOT/<name>/convert.py, next to the datasets repo's _contract.py.
Expects, written by agent/yt_fetch.sh:
  <name>/sources.jsonl     one line per video: id, url, title, uploader, channel_url, upload_date,
                           duration, license, terms_note, retrieved_at, langs, human_subs, transcript_sub, behaviours
  <name>/raw/<id>.wav      audio as downloaded (any rate; transcoded here to 16 kHz mono PCM16)
  <name>/raw/<id>.<lang>.vtt   HUMAN-made subtitles only (never YouTube's automatic captions)
  transcript_sub names the track that writes down what is SPOKEN. "auto" is for videos where both
  languages are spoken and each track holds the words of its own language plus a translation of the
  other: the spoken language of each sentence is then read from an offline ASR decode of its span
  (spans.jsonl -> decode.jsonl), and the track whose text the decode matches is the transcript. A sentence
  the decode matches in no track (a short backchannel decoded in another script) takes the video's language
  when at least DOMINANT_SHARE of the video's sentences are in it.
  Every other track is a translation, matched to sentences by time overlap.
  An optional "clip": [start, end] (seconds) keeps one excerpt of a long video: audio/<id>.wav is that
  excerpt and only cues wholly inside it are used, shifted to the excerpt's clock.

One item = one subtitle sentence (cues merged up to sentence-final punctuation or a pause), as an
offset window into the video's wav; group = the video, so `longform: true` streams a whole video.
An item whose sentence has no time-overlapping cue in the other language keeps no translation in it.

    python <name>/convert.py --name <name> --spans          # writes spans.jsonl for the decode step
    python <name>/convert.py --name <name> [--no-align] [--silver-refs refs.jsonl]
"""
import argparse
import html
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _contract as contract  # noqa: E402

CUE = re.compile(r"(\d+):(\d\d):(\d\d)\.(\d{3}) --> (\d+):(\d\d):(\d\d)\.(\d{3})")
SENTENCE_END = re.compile(r"([.?!。？！…]|[다요죠까네]\.?)[\"')\]]*$")
HANGUL = re.compile(r"[가-힣]")
LATIN = re.compile(r"[A-Za-z]")
NOT_SPEECH = re.compile(r"\[[^\]]*\]|\([^)]*\)|（[^）]*）|♪+|♫+|^\s*[-–]\s*|^\s*>>\s*")
SPEAKER_TAG = re.compile(r"^\s*[A-Z][A-Za-z]{0,15}\s*:\s+|^\s*[가-힣]{1,6}\s*:\s+")
MAX_GAP_SEC = 1.0
MAX_SENTENCE_SEC = 12.0
PAD_SEC = 0.3
MIN_MATCH = 0.3
DOMINANT_SHARE = 0.9


def seconds(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def clean(line: str) -> str:
    line = html.unescape(re.sub(r"<[^>]+>", "", line))
    line = SPEAKER_TAG.sub("", NOT_SPEECH.sub(" ", line))
    return " ".join(line.split())


def read_vtt(path: Path, lang: str) -> list[tuple[float, float, str]]:
    """Cues of one track. Some uploaders put both languages in every cue (one line each) of every
    track; a line written in the other language's script is then dropped from this track."""
    cues, start, end, text = [], None, None, []
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        m = CUE.search(line)
        if m:
            start, end, text = seconds(*m.groups()[:4]), seconds(*m.groups()[4:]), []
        elif line.strip() and start is not None:
            text.append(clean(line))
        elif not line.strip() and start is not None:
            text = [t for t in text if t and (script_lang(t) == lang or not (HANGUL.search(t) or LATIN.search(t)))]
            joined = " ".join(text)
            if joined and (not cues or cues[-1][2] != joined):
                cues.append((start, end, joined))
            start = None
    return cues


def sentences(cues):
    out, cur = [], None
    for s, e, t in cues:
        if cur and (s - cur[1] > MAX_GAP_SEC or e - cur[0] > MAX_SENTENCE_SEC):
            out.append(cur)
            cur = None
        cur = (cur[0], e, f"{cur[2]} {t}") if cur else (s, e, t)
        if SENTENCE_END.search(t):
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return out


def padded(spans: list[tuple[float, float, str]], total: float) -> list[tuple[float, float, str]]:
    out = []
    for k, (s, e, t) in enumerate(spans):
        before = spans[k - 1][1] if k else 0.0
        after = spans[k + 1][0] if k + 1 < len(spans) else total
        s = max(0.0, s - min(PAD_SEC, max(0.0, s - before) / 2))
        e = min(total, e + min(PAD_SEC, max(0.0, after - e) / 2))
        out.append((s, e, t))
    return out


def assign(cues, spans) -> list[str]:
    """Each cue goes to the sentence it overlaps most; a sentence gets the cues assigned to it, in order."""
    parts: list[list[str]] = [[] for _ in spans]
    for cs, ce, t in cues:
        overlaps = [max(0.0, min(ce, e) - max(cs, s)) for s, e, _ in spans]
        best = max(range(len(spans)), key=overlaps.__getitem__, default=None)
        if best is not None and overlaps[best] > 0:
            parts[best].append(t)
    return [" ".join(p) for p in parts]


def script_lang(text: str) -> str:
    return "ko" if len(HANGUL.findall(text)) >= len(LATIN.findall(text)) else "en"


def similarity(a: str, b: str) -> float:
    key = lambda x: "".join(c for c in x.lower() if c.isalnum())  # noqa: E731
    a, b = key(a), key(b)
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def tracks(here: Path, src: dict) -> tuple[dict, str]:
    subs = {lang: read_vtt(here / "raw" / f"{src['id']}.{lang}.vtt", lang) for lang in src["human_subs"]}
    timing = src["transcript_sub"] if src["transcript_sub"] in subs else ("ko" if "ko" in subs else next(iter(subs)))
    return subs, timing


def excerpt(here: Path, src: dict) -> tuple[float, float] | None:
    """The asked-for clip moved inward to sentence boundaries, so no sentence is cut in half."""
    if not src.get("clip"):
        return None
    subs, timing = tracks(here, src)
    inside = [(s, e) for s, e, _ in padded(sentences(subs[timing]), float("inf"))
              if s >= src["clip"][0] and e <= src["clip"][1]]
    return round(inside[0][0], 3), round(inside[-1][1], 3)


def clipped(cues, clip):
    if not clip:
        return cues
    a, b = clip
    return [(max(s, a) - a, min(e, b) - a, t) for s, e, t in cues if a <= (s + e) / 2 <= b]


def make_audio(here: Path, src: dict) -> None:
    wav = here / "audio" / f"{src['id']}.wav"
    if wav.exists():
        return
    clip = excerpt(here, src)
    if not clip:
        contract.transcode(here / "raw" / f"{src['id']}.wav", wav)
        return
    import soundfile as sf
    full = here / "raw" / f"{src['id']}.16k.wav"
    contract.transcode(here / "raw" / f"{src['id']}.wav", full)
    a, b = clip
    audio, sr = sf.read(str(full), start=int(a * contract.SAMPLE_RATE), stop=int(b * contract.SAMPLE_RATE),
                        dtype="int16")
    sf.write(str(wav), audio, sr, format="WAV", subtype="PCM_16")


def video_sentences(here: Path, src: dict):
    """(item id, start, end, {track lang: text}) per sentence, timed on the transcript (or ko) track."""
    subs, timing = tracks(here, src)
    clip = excerpt(here, src)
    subs = {lang: clipped(cues, clip) for lang, cues in subs.items()}
    total = contract.probe_duration(here / "audio" / f"{src['id']}.wav")
    spans = padded(sentences(subs[timing]), total)
    texts = {timing: [t for _, _, t in spans]}
    for lang, cues in subs.items():
        if lang != timing:
            texts[lang] = assign(cues, spans)
    for k, (s, e, _) in enumerate(spans):
        yield f"{src['id']}_{k:04d}", s, e, {lang: texts[lang][k] for lang in texts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--spans", action="store_true", help="write spans.jsonl (sentence windows) and stop")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--silver-refs", type=Path, help="jsonl {id, translations:{lang:text}} made by a model")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    sources = [json.loads(line) for line in (here / "sources.jsonl").read_text().splitlines() if line.strip()]
    missing = [s["id"] for s in sources if not s.get("license") or not s.get("terms_note")]
    if missing:
        raise SystemExit(f"license or terms_note missing for {missing}: record them before converting")
    (here / "audio").mkdir(exist_ok=True)
    for src in sources:
        make_audio(here, src)

    if args.spans:
        with (here / "spans.jsonl").open("w") as f:
            for src in sources:
                for item_id, s, e, texts in video_sentences(here, src):
                    f.write(json.dumps({"id": item_id, "audio": str(here / "audio" / f"{src['id']}.wav"),
                                        "offset": round(s, 3), "duration": round(e - s, 3), "texts": texts},
                                       ensure_ascii=False) + "\n")
        print(f"spans -> {here / 'spans.jsonl'}")
        return

    decode_path = here / "decode.jsonl"
    decoded = {}
    if decode_path.exists():
        decoded = {r["id"]: r["text"] for r in map(json.loads, decode_path.read_text().splitlines()) if r}
    rows, langs, tgts, dropped, fallbacks = [], set(), set(), [], []
    for src in sources:
        vid = src["id"]
        spoken = src["langs"]
        found_sentences = list(video_sentences(here, src))
        picks = {}
        if src["transcript_sub"] == "auto":
            for item_id, _, _, texts in found_sentences:
                if item_id not in decoded:
                    raise SystemExit(f"{item_id}: no decode for an auto video; run --spans and the decode step")
                scores = {lang: similarity(decoded[item_id], t) for lang, t in texts.items() if t}
                best = max(scores, key=scores.get, default=None)
                if best is not None and scores[best] >= MIN_MATCH:
                    picks[item_id] = best
            counts = {lang: list(picks.values()).count(lang) for lang in set(picks.values())}
            main = max(counts, key=counts.get, default=None)
            settled = main if main and counts[main] >= DOMINANT_SHARE * len(found_sentences) else None
        for item_id, s, e, texts in found_sentences:
            if src["transcript_sub"] == "auto":
                src_lang = picks.get(item_id) or settled
                if src_lang is None or not texts.get(src_lang):
                    dropped.append((item_id, "no track matches the speech", 0))
                    continue
                if item_id not in picks:
                    fallbacks.append(item_id)
                text = texts[src_lang]
            else:
                text = texts[src["transcript_sub"]]
                src_lang = script_lang(text) if len(spoken) > 1 else spoken[0]
            if not text.strip():
                dropped.append((item_id, "empty transcript", 0))
                continue
            trans = {src_lang: text}
            for other, found in texts.items():
                if other != src_lang and found and script_lang(found) == other:
                    trans[other] = found
                    tgts.add(other)
            rows.append(contract.row(item_id=item_id, audio_rel=f"audio/{vid}.wav", duration=e - s, offset=s,
                                     src_lang=src_lang, transcript=text, group=vid, translations=trans))
            langs.add(src_lang)
    if args.silver_refs:
        silver = {r["id"]: r["translations"] for r in map(json.loads, args.silver_refs.read_text().splitlines())}
        for r in rows:
            for lang, text in silver.get(r["id"], {}).items():
                r["reference"]["translations"].setdefault(lang, text)
                tgts.add(lang)
    rows.sort(key=lambda r: (r["group"], r["offset"]))
    if fallbacks:
        print(f"  {len(fallbacks)} items matched no track (decode empty or in another script) and took their "
              f"video's language: {fallbacks}", file=sys.stderr)
    for item_id, why, score in dropped:
        print(f"  dropped {item_id}: {why} ({score})", file=sys.stderr)
    contract.report_lengths("transcripts", [r["reference"]["transcript"] for r in rows])
    gaps = {lang: [r["id"] for r in rows if lang not in r["reference"]["translations"]] for lang in tgts | langs}
    for lang, ids in gaps.items():
        if ids:
            print(f"  {len(ids)} items lack a {lang} reference (e.g. {ids[:3]}); they are left out of "
                  f"translation scoring into {lang}", file=sys.stderr)
    complete = sorted(lang for lang in tgts | langs if not gaps[lang])
    contract.write_manifest(here, rows)
    contract.write_spec(here, name=args.name, split="test", languages=sorted(langs),
                        primary_metric="cer" if "ko" in langs else "wer",
                        translations=complete, group_rule="video (one YouTube recording)",
                        bench_defaults={"trailing_silence_ms": 4000, "chunk_size_ms": 200,
                                        "send_interval_ms": 200},
                        extra={"reference_quality": ("human subtitles, gaps filled by model-made (silver) translations"
                                                     if args.silver_refs else "human subtitles"),
                               "partial_translations": {lang: len(ids) for lang, ids in gaps.items() if ids},
                               "sources": [{k: s.get(k) for k in ("id", "url", "title", "uploader", "license",
                                                                  "terms_note", "behaviours")}
                                           | {"excerpt_sec": excerpt(here, s)} for s in sources],
                               "use": "internal research only; do not redistribute audio"})
    if not args.no_align:
        contract.align(here)
    sys.exit(contract.verify(here))


if __name__ == "__main__":
    main()
