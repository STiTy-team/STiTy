"""Numbers only: how far the two recognizers agree, per recording.

usage: agreement.py WORK_DIR
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    sealed = json.loads((HERE / "split.json").read_text())["sealed"]
    listed = {row.split("\t")[0]: row.split("\t")[1:] for row in (HERE / "shortlist.tsv").read_text().splitlines()}
    lines, every = [], []
    for path in sorted((Path(sys.argv[1]) / "review").glob("*.json")):
        turns = json.loads(path.read_text())["turns"]
        scores = [t["alike"] for t in turns]
        every += scores
        langs = Counter(t["qwen"]["lang"] for t in turns).most_common(3)
        lines.append((round(sum(scores) / max(1, len(scores)), 2), path.stem, *listed[path.stem], len(turns),
                      "sealed" if path.stem in sealed else "dev", " ".join(f"{k}:{n}" for k, n in langs)))
    print(len(every), "turns,", sum(s >= 0.85 for s in every), "agree,", sum(s < 0.5 for s in every), "differ strongly")
    for line in sorted(lines):
        print(*line)


if __name__ == "__main__":
    main()
