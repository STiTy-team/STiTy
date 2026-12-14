#!/usr/bin/env python3
"""YouTube recordings -> the bench dataset contract (datasets repo layout).

Lives at $STITY_DATA_ROOT/<name>/convert.py, next to the datasets repo's _contract.py.
Expects, written by agent/yt_fetch.sh:
  <name>/sources.jsonl     one line per video: id, url, title, uploader, channel_url, upload_date,
                           duration, license, terms_note, retrieved_at, langs, human_subs, transcript_sub, behaviours
  <name>/raw/<id>.wav      audio as downloaded (any rate; transcoded here to 16 kHz mono PCM16)
  <name>/raw/<id>.<lang>.vtt   HUMAN-made subtitles only (never YouTube's automatic captions)
  transcript_sub (in sources.jsonl) names the track that writes down what is SPOKEN, in the language
  spoken (for code-switched talk, lines switch language with the speaker); every other track is
  treated as a translation and matched by time.

One item = one subtitle sentence (cues merged up to sentence-final punctuation or a pause), as an
offset window into the video's wav; group = the video, so `longform: true` streams a whole video.
Translations come from the other language's human subtitles, matched by time overlap.

    uv run python <name>/convert.py --name <name> [--no-align] [--silver-refs refs.jsonl]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _contract as contract  # noqa: E402

CUE = re.compile(r"(\d+):(\d\d):(\d\d)\.(\d{3}) --> (\d+):(\d\d):(\d\d)\.(\d{3})")
SENTENCE_END = re.compile(r"[.?!。？！]$|[다요죠까네]\.?$")
HANGUL = re.compile(r"[가-힣]")
MAX_GAP_SEC = 1.0
MAX_SENTENCE_SEC = 25.0


def seconds(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def read_vtt(path: Path) -> list[tuple[float, float, str]]:
    cues, start, end, text = [], None, None, []
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        m = CUE.search(line)
        if m:
            start, end, text = seconds(*m.groups()[:4]), seconds(*m.groups()[4:]), []
        elif line.strip() and start is not None:
            text.append(re.sub(r"<[^>]+>", "", line).strip())
        elif not line.strip() and start is not None:
            joined = " ".join(t for t in text if t)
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


def overlapping(cues, s: float, e: float) -> str:
    return " ".join(t for cs, ce, t in cues if s <= (cs + ce) / 2 <= e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--silver-refs", type=Path, help="jsonl {id, translations:{lang:text}} made by a model")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    sources = [json.loads(line) for line in (here / "sources.jsonl").read_text().splitlines() if line.strip()]
    missing = [s["id"] for s in sources if not s.get("license") or not s.get("terms_note")]
    if missing:
        raise SystemExit(f"license or terms_note missing for {missing}: record them before converting")
    (here / "audio").mkdir(exist_ok=True)
    rows, langs, tgts = [], set(), set()
    for src in sources:
        vid = src["id"]
        wav = here / "audio" / f"{vid}.wav"
        if not wav.exists():
            contract.transcode(here / "raw" / f"{vid}.wav", wav)
        subs = {lang: read_vtt(here / "raw" / f"{vid}.{lang}.vtt") for lang in src["human_subs"]}
        spoken = src["langs"]
        track = src["transcript_sub"]
        for k, (s, e, text) in enumerate(sentences(subs[track])):
            src_lang = ("ko" if HANGUL.search(text) else "en") if len(spoken) > 1 else spoken[0]
            trans = {src_lang: text}
            for other, cues in subs.items():
                if other not in (track, src_lang):
                    found = overlapping(cues, s, e)
                    if found:
                        trans[other] = found
                        tgts.add(other)
            rows.append(contract.row(item_id=f"{vid}_{k:04d}", audio_rel=f"audio/{vid}.wav",
                                     duration=e - s, offset=s, src_lang=src_lang, transcript=text,
                                     group=vid, translations=trans))
            langs.add(src_lang)
    if args.silver_refs:
        silver = {r["id"]: r["translations"] for r in map(json.loads, args.silver_refs.read_text().splitlines())}
        for r in rows:
            for lang, text in silver.get(r["id"], {}).items():
                r["reference"]["translations"].setdefault(lang, text)
                tgts.add(lang)
    rows.sort(key=lambda r: (r["group"], r["offset"]))
    gaps = {lang: [r["id"] for r in rows if lang not in r["reference"]["translations"]] for lang in tgts | langs}
    gaps = {lang: ids for lang, ids in gaps.items() if ids}
    if gaps:
        for lang, ids in gaps.items():
            print(f"  {len(ids)} items lack a {lang} reference (e.g. {ids[:3]}): add them with --silver-refs, "
                  f"or drop {lang} as a target for this dataset", file=sys.stderr)
    contract.write_manifest(here, rows)
    contract.write_spec(here, name=args.name, split="test", languages=sorted(langs),
                        primary_metric="cer" if "ko" in langs else "wer",
                        translations=sorted(tgts | langs), group_rule="video (one YouTube recording)",
                        bench_defaults={"trailing_silence_ms": 4000, "chunk_size_ms": 200,
                                        "send_interval_ms": 200},
                        extra={"reference_quality": ("human subtitles, gaps filled by model-made (silver) translations" if args.silver_refs else "human subtitles"),
                               "sources": [{k: s.get(k) for k in ("id", "url", "license", "terms_note",
                                                                  "behaviours")} for s in sources],
                               "use": "internal research only; do not redistribute audio"})
    if not args.no_align:
        contract.align(here)
    sys.exit(contract.verify(here))


if __name__ == "__main__":
    main()
