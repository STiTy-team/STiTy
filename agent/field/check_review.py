"""Check reviewed recordings against what the recognizers heard; prints ids and numbers, never text.

usage: check_review.py WORK_DIR
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from make_review import alike

DROPS = {"no-speech", "unclear", "song", "other-language"}
LANGUAGES = {"ko", "en", "ja", "zh", "es", "fr", "vi"}
SUPPORTED, HANGUL = 0.5, re.compile(r"[가-힣]")


def problems(turn, v):
    if "drop" in v:
        return [] if v["drop"] in DROPS else ["unknown drop reason"]
    if not all(isinstance(v.get(k), str) and v[k].strip() for k in ("lang", "text", "en", "ko")) or "sure" not in v:
        return ["missing field"]
    found = []
    if v["lang"] not in LANGUAGES:
        found.append("language outside the seven")
    sources = [turn["whisper"]["text"], turn["qwen"]["text"], *(turn.get("subtitles") or {}).values()]
    if max(alike(s, v["text"]) for s in sources) < SUPPORTED:
        found.append("text not supported by any source")
    if HANGUL.search(v["en"]) and v["lang"] != "en":
        found.append("Korean left in English")
    if not HANGUL.search(v["ko"]) and len(v["ko"]) > 12:
        found.append("no Korean in Korean")
    if v["lang"] in ("ko", "en") and alike(v[v["lang"]], v["text"]) < 0.9:
        found.append("own-language copy differs")
    return found


def main():
    work = Path(sys.argv[1])
    totals, kinds, reviewed = Counter(), Counter(), 0
    for path in sorted((work / "review").glob("*.json")):
        out = work / "reviewed" / f"{path.stem}.jsonl"
        if not out.exists():
            continue
        reviewed += 1
        turns = json.loads(path.read_text())["turns"]
        verdicts = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
        if [v["i"] for v in verdicts] != [t["i"] for t in turns]:
            print(path.stem, "turn numbers do not match")
            continue
        bad = Counter()
        for turn, v in zip(turns, verdicts):
            bad.update(problems(turn, v))
            totals["dropped" if "drop" in v else "sure" if v.get("sure") else "unsure"] += 1
        kinds += bad
        if bad:
            print(path.stem, len(turns), dict(bad))
    print(reviewed, "recordings", dict(totals), dict(kinds))


main()
