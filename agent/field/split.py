"""Draw the sealed part by channel, from titles and settings only, before any transcript exists.

usage: split.py WORK_DIR
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED, SEALED_SHARE = 20270101, 0.3


def main():
    raw = Path(sys.argv[1]) / "raw"
    listed = [line.split("\t") for line in (HERE / "shortlist.tsv").read_text().splitlines()]
    channels = defaultdict(list)
    for video_id, setting, stress in listed:
        info = raw / f"{video_id}.info.json"
        if info.exists():
            channels[json.loads(info.read_text())["channel_id"]].append((video_id, setting, stress))
    total = defaultdict(int)
    for rows in channels.values():
        for _, _, stress in rows:
            total[stress] += 1
    rng = random.Random(SEED)
    order = sorted(channels)
    rng.shuffle(order)
    sealed, taken = [], defaultdict(int)
    for channel in order:
        rows = channels[channel]
        need = [stress for _, _, stress in rows if taken[stress] + 1 <= round(total[stress] * SEALED_SHARE)]
        if len(need) == len(rows):
            sealed += [video_id for video_id, _, _ in rows]
            for _, _, stress in rows:
                taken[stress] += 1
    everything = [video_id for rows in channels.values() for video_id, _, _ in rows]
    out = {"seed": SEED, "by": "channel", "sealed": sorted(sealed), "dev": sorted(set(everything) - set(sealed))}
    (HERE / "split.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(out["dev"]), "dev,", len(sealed), "sealed")
    for stress in sorted(total):
        print(f"{stress:18} {total[stress]:3} {taken[stress]:3}")


main()
