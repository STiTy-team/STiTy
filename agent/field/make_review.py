"""Put both machine hearings and any uploader subtitles of a recording side by side for a reviewer.

usage: make_review.py WORK_DIR
"""
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

CUE = re.compile(r"(?:(\d+):)?(\d+):(\d+)\.(\d+) --> (?:(\d+):)?(\d+):(\d+)\.(\d+)")


def seconds(h, m, s, ms):
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def cues(path):
    out, span = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        hit = CUE.match(line)
        if hit:
            g = hit.groups()
            span = [seconds(*g[:4]), seconds(*g[4:]), ""]
            out.append(span)
        elif span is not None and line.strip():
            span[2] = (span[2] + " " + re.sub(r"<[^>]+>", "", line)).strip()
        elif not line.strip():
            span = None
    return out


def plain(text):
    return "".join(c for c in text.lower() if c.isalnum())


def alike(a, b):
    a, b = plain(a), plain(b)
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def main():
    data = Path(sys.argv[1])
    (data / "review").mkdir(exist_ok=True)
    made = 0
    for path in sorted((data / "turns").glob("*.json")):
        cut = json.loads(path.read_text())
        heard = [data / "heard" / f"{path.stem}.{kind}.json" for kind in ("whisper", "qwen")]
        if not all(p.exists() for p in heard):
            continue
        whisper, qwen = (json.loads(p.read_text()) for p in heard)
        info = json.loads((data / "raw" / f"{path.stem}.info.json").read_text())
        manual = {}
        for vtt in sorted((data / "raw").glob(f"{path.stem}.*.vtt")):
            manual[vtt.name.split(".")[-2]] = cues(vtt)
        start = cut["excerpt"][0]
        turns = []
        for i, (a, b) in enumerate(cut["turns"]):
            subs = {lang: " ".join(t for s, e, t in rows if min(e, b + start) - max(s, a + start) > 0.3 * (e - s))
                    for lang, rows in manual.items()}
            turns.append({"i": i, "start": a, "end": b, "whisper": whisper[i], "qwen": qwen[i],
                          "alike": round(alike(whisper[i]["text"], qwen[i]["text"]), 2),
                          **({"subtitles": subs} if any(subs.values()) else {})})
        (data / "review" / f"{path.stem}.json").write_text(json.dumps(
            {"id": path.stem, "title": info["title"], "turns": turns}, ensure_ascii=False, indent=1))
        made += 1
    print(made, "recordings ready for review")


if __name__ == "__main__":
    main()
