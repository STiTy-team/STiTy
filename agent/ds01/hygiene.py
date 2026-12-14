"""Data hygiene for northstar-v3: counts, durations, outliers, and subtitle/audio sync against an offline decode.

usage: python3 -I agent/ds01/hygiene.py $STITY_DATA_ROOT/northstar-v3 [--show-dev 3] [--json out.json]
Sync: character similarity between each item's human transcript and the offline Cohere decode of the same
span (0..1). Low similarity across a whole video means the subtitles are shifted or paraphrased. Text is
printed only for dev videos (held-out videos get numbers only).
"""
import argparse
import json
import random
import statistics
from difflib import SequenceMatcher
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("data", type=Path)
ap.add_argument("--show-dev", type=int, default=3)
ap.add_argument("--json", type=Path)
args = ap.parse_args()
split = json.loads((Path(__file__).parent / "split.json").read_text())
rows = [json.loads(line) for line in (args.data / "manifest.jsonl").read_text().splitlines() if line.strip()]
decode = {r["id"]: r["text"] for r in map(json.loads, (args.data / "decode.jsonl").read_text().splitlines())}


def key(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def sim(a: str, b: str) -> float:
    a, b = key(a), key(b)
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


out = {}
for side in ("dev_videos", "test_videos"):
    for vid in split[side]:
        items = [r for r in rows if r["group"] == vid]
        dur = [r["duration"] for r in items]
        words = [len(r["reference"]["transcript"].split()) for r in items]
        sims = [sim(r["reference"]["transcript"], decode.get(r["id"], "")) for r in items]
        out[vid] = {
            "side": side.split("_")[0], "items": len(items), "speech_min": round(sum(dur) / 60, 2),
            "ko_items": sum(r["src_lang"] == "ko" for r in items), "en_items": sum(r["src_lang"] == "en" for r in items),
            "dur_mean": round(statistics.mean(dur), 2), "dur_max": round(max(dur), 2), "words_max": max(words),
            "has_en": sum(bool(r["reference"]["translations"].get("en")) for r in items),
            "has_ko": sum(bool(r["reference"]["translations"].get("ko")) for r in items),
            "sync_sim_median": round(statistics.median(sims), 3),
            "sync_sim_low_share": round(sum(s < 0.3 for s in sims) / len(sims), 3),
        }
        print(vid, out[vid])
        if side == "dev_videos" and args.show_dev:
            for r in random.Random(20261215).sample(items, args.show_dev):
                print(f"   {r['id']} t={r['offset']:.1f}s+{r['duration']:.1f} [{r['src_lang']}] sim={sim(r['reference']['transcript'], decode.get(r['id'], '')):.2f}")
                print(f"      subtitle: {r['reference']['transcript']}")
                print(f"      decode:   {decode.get(r['id'], '')}")
                other = {k: v for k, v in r["reference"]["translations"].items() if k != r["src_lang"]}
                print(f"      translation: {other}")
if args.json:
    args.json.write_text(json.dumps(out, indent=1, ensure_ascii=False))
