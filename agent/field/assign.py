"""Split the unreviewed recordings into even batches, never mixing dev and sealed ones.

usage: assign.py WORK_DIR DEV_BATCHES SEALED_BATCHES
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    work = Path(sys.argv[1])
    parts = json.loads((HERE / "split.json").read_text())
    spoken = {row.split("\t")[0] for row in (HERE / "shortlist.tsv").read_text().splitlines() if row.split("\t")[1] != "nonspeech"}
    (work / "batches").mkdir(exist_ok=True)
    (work / "reviewed").mkdir(exist_ok=True)
    for part, count in (("dev", int(sys.argv[2])), ("sealed", int(sys.argv[3]))):
        sizes = {v: len(json.loads((work / "review" / f"{v}.json").read_text())["turns"])
                 for v in parts[part] if v in spoken and (work / "review" / f"{v}.json").exists()
                 and not (work / "reviewed" / f"{v}.jsonl").exists()}
        batches = [[] for _ in range(count)]
        for video_id in sorted(sizes, key=sizes.get, reverse=True):
            min(batches, key=lambda b: sum(sizes[v] for v in b)).append(video_id)
        for k, batch in enumerate(batches):
            (work / "batches" / f"{part}{k}.txt").write_text("\n".join(batch) + "\n")
            print(part, k, len(batch), "recordings", sum(sizes[v] for v in batch), "turns")


main()
