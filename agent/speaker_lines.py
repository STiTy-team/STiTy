"""How many committed lines carry the right speaker, by text match with the reference turns.

usage: python agent/speaker_lines.py RUN_DIR...
A label counts as right when its line comes from the person that label mostly stands for in that clip.
"""
import difflib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def plain(text):
    return re.sub(r"\W", "", text.lower())


def overlap(line, turn):
    blocks = difflib.SequenceMatcher(None, line, turn, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size > 1) / max(1, min(len(line), len(turn)))


def speakers_of(dataset_root, audio):
    root = Path(audio).parent.parent
    return {
        (round(r["offset"], 2), r["reference"]["transcript"]): r["speaker"]
        for r in map(json.loads, (root / "manifest.jsonl").open())
        if Path(r["audio"]).name == Path(audio).name
    }


def score(run):
    total = Counter()
    for item in map(json.loads, (Path(run) / "items.jsonl").open()):
        who = speakers_of(None, item["audio"])
        turns = [
            (s["offset"], plain(s["transcript"]), who.get((round(s["offset"], 2), s["transcript"])))
            for s in item["reference_segmentation"]
        ]
        votes, lines = defaultdict(Counter), []
        for x in item["records"]:
            if x["type"] != "transcribed" or len(plain(x["original"])) < 4:
                continue
            near = [t for t in turns if t[0] - 2 < x["audio"] < t[0] + 20 and t[2]]
            best = max(near, key=lambda t: overlap(plain(x["original"]), t[1]), default=None)
            if best is None or overlap(plain(x["original"]), best[1]) < 0.6:
                continue
            label = x.get("speaker") or ""
            lines.append((label, best[2]))
            if label:
                votes[label][best[2]] += 1
        owner = {label: c.most_common(1)[0][0] for label, c in votes.items()}
        main = {}
        for label, person in owner.items():
            if person not in main or votes[label][person] > votes[main[person]][person]:
                main[person] = label
        right = sum(main.get(p) == label for label, p in lines)
        pure = sum(bool(label) and owner[label] == p for label, p in lines)
        total.update(lines=len(lines), right=right, pure=pure, unlabelled=sum(not la for la, _ in lines),
                     people=len({p for _, p in lines}), labels=len(votes))
        print(f"  {item['id']:14} lines {len(lines):3} right {right:3} people {len({p for _, p in lines})} labels {len(votes)}")
    print(Path(run).name, dict(total), f"right {100 * total['right'] / max(1, total['lines']):.1f}% never mixed {100 * total['pure'] / max(1, total['lines']):.1f}%")


for run in sys.argv[1:]:
    score(run)
