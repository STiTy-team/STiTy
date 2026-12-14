"""EP: the real pause (reference word alignment) at every commit boundary, split by true and false sentence breaks.

usage: python3 -I agent/ep/gaps.py RUN_DIR --offline agent/ep/offline_<set>.jsonl [--ids file.json:key] [--json OUT]
For each boundary between two commits of one item: the gap between the end of the aligned reference word and the
start of the next one. A boundary is false as in rank.py. Answers: would an endpoint that needs real silence
(VAD) still fire at the false breaks, and did the true sentence ends have a pause it could use?
"""
import argparse
import ast
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank


def word_chars(words):
    out = []
    for w, x in enumerate(words):
        out += [(c, w) for c, _ in rank.chars(x["word"])]
    return out


def boundary_words(commits, words):
    wc = word_chars(words)
    hyp, bounds = [], []
    for k, text in enumerate(commits):
        hyp += [c for c, _ in rank.chars(text)]
        if k < len(commits) - 1:
            bounds.append(len(hyp))
    sm = difflib.SequenceMatcher(None, [c for c, _ in wc], hyp, autojunk=False)
    jmap = {}
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        for d in range(j2 - j1):
            jmap[j1 + d] = i1 + min(d, max(i2 - i1 - 1, 0)) if op != "insert" else max(i1 - 1, -1)
    out = []
    for b in bounds:
        i = jmap.get(b - 1, -1) if 0 < b < len(hyp) else -1
        out.append(wc[i][1] if 0 <= i < len(wc) else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--offline", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--json")
    a = ap.parse_args()
    keep = None
    if a.ids:
        f, key = a.ids.split(":")
        keep = set(json.load(open(f))[key])
    offline = {json.loads(l)["id"]: " ".join(json.loads(l)["words"]) for l in open(a.offline)}
    res = {"true": [], "false": []}
    for line in open(Path(a.run) / "items.jsonl"):
        r = json.loads(line)
        if keep is not None and r["id"] not in keep:
            continue
        texts = [x["original"] for x in r["records"] if x["type"] == "translated"]
        if len(texts) < 2:
            continue
        al = r.get("reference_alignment")
        words = ast.literal_eval(al) if isinstance(al, str) else al
        if not words:
            continue
        fbs = set(rank.breaks_against(texts, r["reference"]))
        off = offline.get(r["id"])
        if off is not None:
            fbs &= set(rank.breaks_against(texts, off))
        for k, w in enumerate(boundary_words(texts, words)):
            if w is None or w + 1 >= len(words):
                continue
            gap = round(words[w + 1]["start"] - words[w]["end"], 3)
            res["false" if k in fbs else "true"].append(gap)
    out = {}
    for kind, gaps in res.items():
        gaps.sort()
        n = len(gaps)
        out[kind] = {"n": n, "median_gap": gaps[n // 2] if n else None,
                     "share_gap_ge_0.6": round(sum(g >= 0.6 for g in gaps) / n, 3) if n else None,
                     "share_gap_ge_0.3": round(sum(g >= 0.3 for g in gaps) / n, 3) if n else None}
    print(json.dumps(out))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
