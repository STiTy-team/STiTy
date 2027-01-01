"""Turn reviewed recordings into bench datasets: northstar-field, northstar-field-sealed and northstar-field-silent.

usage: build.py WORK_DIR DATASETS_REPO OUT_DIR CONFIGS_DIR
"""
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

import yaml

from check_review import problems
from make_review import alike

HERE = Path(__file__).resolve().parent
MIN_ITEMS = 4
MIN_ALIKE, MAX_WORDS_PER_SEC, MAX_CHARS_PER_SEC = 0.85, 7.0, 16.0
SPACED = {"ko", "en", "es", "fr", "vi"}
LANGUAGES = ["ko", "en", "ja", "zh", "es", "fr", "vi"]
BENCH = {"trailing_silence_ms": 4000, "chunk_size_ms": 200, "send_interval_ms": 200}


def tier(turn, text, lang):
    subtitle = (turn.get("subtitles") or {}).get(lang, "")
    if subtitle and alike(subtitle, text) >= MIN_ALIKE:
        return "human"
    if min(alike(turn["whisper"]["text"], text), alike(turn["qwen"]["text"], text)) >= MIN_ALIKE:
        return "agreed"
    return "judged"


def too_fast(text, lang, duration):
    if lang in SPACED:
        return len(text.split()) > MAX_WORDS_PER_SEC * duration + 2
    return len(text) > MAX_CHARS_PER_SEC * duration + 4


def rows_of(contract, data, video_id, setting, stress):
    review = json.loads((data / "review" / f"{video_id}.json").read_text())
    verdicts = {v["i"]: v for v in map(json.loads, (data / "reviewed" / f"{video_id}.jsonl").read_text().splitlines())}
    missing = {t["i"] for t in review["turns"]} ^ set(verdicts)
    if missing:
        raise SystemExit(f"{video_id}: turns without a verdict {sorted(missing)}")
    rows, dropped = [], Counter()
    for turn in review["turns"]:
        v = verdicts[turn["i"]]
        if "drop" in v:
            dropped[v["drop"]] += 1
            continue
        duration = turn["end"] - turn["start"]
        if v["lang"] not in LANGUAGES or not all(v[k].strip() for k in ("text", "en", "ko")):
            dropped["unsupported"] += 1
            continue
        if too_fast(v["text"], v["lang"], duration):
            dropped["too-fast"] += 1
            continue
        if v["lang"] in ("ko", "en"):
            v[v["lang"]] = v["text"]
        trusted = v["sure"] and not problems(turn, v)
        quality = tier(turn, v["text"], v["lang"]) if trusted else "unsure"
        row = contract.row(item_id=f"{video_id}_{turn['i']:03d}", audio_rel=f"audio/{video_id}.wav", duration=duration,
                           src_lang=v["lang"], transcript=v["text"].strip(), group=video_id, offset=turn["start"],
                           translations={"en": v["en"].strip(), "ko": v["ko"].strip()})
        rows.append({**row, "setting": setting, "stress": stress, "quality": quality})
    return rows, dropped


def link_audio(data, target, video_ids):
    (target / "audio").mkdir(parents=True, exist_ok=True)
    for video_id in video_ids:
        out = target / "audio" / f"{video_id}.wav"
        if not out.exists():
            os.link(data / "audio" / f"{video_id}.wav", out)


def source(data, video_id, setting, stress, part):
    info = json.loads((data / "raw" / f"{video_id}.info.json").read_text())
    if "Creative Commons" not in (info.get("license") or ""):
        raise SystemExit(f"{video_id}: licence is {info.get('license')}")
    return {"id": video_id, "url": info["webpage_url"], "title": info["title"], "channel": info.get("channel"),
            "channel_url": info.get("channel_url"), "license": info["license"], "upload_date": info.get("upload_date"),
            "changes": "excerpt cut, converted to 16 kHz mono", "setting": setting, "stress": stress, "part": part,
            "excerpt": json.loads((data / "turns" / f"{video_id}.json").read_text())["excerpt"]}


def write(contract, target, rows, sources, *, split, transcript=True):
    contract.write_spec(target, name=target.name, split=split, languages=LANGUAGES, primary_metric="cer",
                        translations=["en", "ko"] if transcript else [], transcript=transcript,
                        group_rule="one excerpt of one recording", bench_defaults=BENCH)
    contract.write_manifest(target, rows)
    (target / "sources.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sources))
    if contract.verify(target):
        raise SystemExit(f"{target.name}: the contract check failed")
    (target / ".status").write_text("success\n")


def config(folder, name, dataset, description, tags, target, **pick):
    spec = {"meta": {"version": 1, "description": description, "tags": ["northstar-field", "youtube", "agent", *tags]},
            "dataset": {"name": dataset, **pick}, "target": target}
    (folder / f"{name}.yml").write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False, width=10 ** 6))


def main():
    data, repo, out, configs = (Path(a).resolve() for a in sys.argv[1:5])
    sys.path.insert(0, str(repo))
    import _contract as contract
    listed = [line.split("\t") for line in (HERE / "shortlist.tsv").read_text().splitlines()]
    parts = json.loads((HERE / "split.json").read_text())
    kept = {"dev": [], "sealed": [], "silent": []}
    sources = {"dev": [], "sealed": [], "silent": []}
    dropped = Counter()
    for video_id, setting, stress in listed:
        if setting == "nonspeech":
            audio = data / "audio" / f"{video_id}.wav"
            if audio.exists():
                kept["silent"].append({**contract.row(item_id=video_id, audio_rel=f"audio/{video_id}.wav", src_lang="ko",
                                                      duration=contract.probe_duration(audio), offset=0.0),
                                       "setting": setting, "stress": stress})
                sources["silent"].append(source(data, video_id, setting, stress, "silent"))
            continue
        if not (data / "reviewed" / f"{video_id}.jsonl").exists():
            continue
        part = "sealed" if video_id in parts["sealed"] else "dev"
        rows, gone = rows_of(contract, data, video_id, setting, stress)
        dropped += gone
        if len(rows) < MIN_ITEMS:
            print("left out, too little usable speech:", video_id)
            continue
        kept[part] += rows
        spoken = [r["src_lang"] for r in rows]
        sources[part].append({**source(data, video_id, setting, stress, part), "languages": dict(Counter(spoken)),
                              "language_changes": sum(a != b for a, b in zip(spoken, spoken[1:]))})
    targets = {"dev": out / "northstar-field", "sealed": out / "northstar-field-sealed", "silent": out / "northstar-field-silent"}
    for part, target in targets.items():
        link_audio(data, target, [s["id"] for s in sources[part]])
        write(contract, target, kept[part], sources[part], split=part, transcript=part != "silent")
        seconds = sum(r["duration"] for r in kept[part])
        print(part, len(sources[part]), "recordings,", len(kept[part]), "items,", round(seconds / 60, 1), "min;",
              dict(Counter(r.get("quality", "-") for r in kept[part])), dict(Counter(r["src_lang"] for r in kept[part])))
        if part != "silent":
            words = [len(r["reference"]["transcript"].split()) for r in kept[part]]
            print("  words: median", statistics.median(words), "max", max(words))
    print("turns left out:", dict(dropped))
    scored = [r["id"] for r in kept["dev"] if r["quality"] != "unsure"]
    for target in ("en", "ko"):
        name = f"northstar-field_open-{target}"
        config(configs, f"{name}_dev", "northstar-field", "field recordings, dev, one sentence at a time, trusted references only", ["dev"], target, ids=scored)
        config(configs, f"{name}_devlong", "northstar-field", "field recordings, dev, each recording as one live session", ["dev", "longform"], target, longform=True)
        config(configs, f"{name}_sealedlong", "northstar-field-sealed", "field recordings, sealed: numbers only, releases only", ["sealed", "longform"], target, longform=True)
        config(configs, f"{name}_silentlong", "northstar-field-silent", "no conversation to translate: any caption is invented", ["dev", "noise", "longform"], target, longform=True)


main()
