"""Where the delay comes from (dev runs only). Each source word: spoken -> first heard -> its line cut -> its line's last translation.
Then the saved run is re-timed as if one wait were gone, and scored with the delay metric.
usage (bench env): python agent/wait_lab.py RUN [RUN ...]"""
import copy
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.metrics.latency import longyaal  # noqa: E402

norm = lambda w: re.sub(r"[^\w]", "", w).lower()  # noqa: E731


def lines_of(rec):
    tr = [r for r in rec if r["type"] == "transcribed"]
    tl = [r for r in rec if r["type"] == "translated" and r.get("original")]
    left, out = list(tl), []
    for a in tr:
        b = next((x for x in left if x["original"] == a["original"] and x["decision_audio_sec"] == a["decision_audio_sec"]), None)
        if b is not None:
            left.remove(b)
            out.append((a, b))
    return out


def first_shown(rec, line, since):
    want = "".join(map(norm, line["original"].split()))
    for r in rec:
        if r["type"] == "partial" and since <= r["audio"] <= line["decision_audio_sec"] and "".join(map(norm, r["text"].split())).startswith(want):
            return r["audio"]
    return line["decision_audio_sec"]


for run in sys.argv[1:]:
    rows = [json.loads(l) for l in open(run + "/items.jsonl")]
    target = json.load(open(run + "/summary.json"))["config"]["target"]
    print("==", run.split("/")[-1], "->", target)
    stage, early, by_reason = {"spoken->heard": [], "heard->cut": [], "cut->translated": []}, {}, {}
    for row in rows:
        rec, pairs, since = row["records"], lines_of(row["records"]), 0.0
        ref = [(norm(w["word"]), w["end"]) for w in row["reference_alignment"]]
        hyp = [(norm(w), k) for k, (a, _) in enumerate(pairs) for w in a["original"].split()]
        match = SequenceMatcher(None, [w for w, _ in ref], [w for w, _ in hyp], autojunk=False).get_matching_blocks()
        last_end = {}
        for i, j, n in match:
            for d in range(n):
                if ref[i + d][1] is not None:
                    last_end[hyp[j + d][1]] = max(last_end.get(hyp[j + d][1], 0), ref[i + d][1])
        for k, (a, b) in enumerate(pairs):
            cut, shown = a["decision_audio_sec"], first_shown(rec, a, since)
            early[id(b)] = shown
            since = cut
            if k in last_end and a["language"] != target and cut - last_end[k] < 8:
                stage["spoken->heard"].append(shown - last_end[k])
                stage["heard->cut"].append(cut - shown)
                stage["cut->translated"].append((b.get("translated_elapsed_sec") or 0) - (a.get("committed_elapsed_sec") or 0))
                by_reason.setdefault(a["commit_reason"], []).append(cut - last_end[k])
    print("  last word of a line, seconds (mean, median):", {k: (round(mean(v), 2), round(median(v), 2)) for k, v in stage.items()})
    print("  last word spoken -> line cut, by reason:", {k: (len(v), round(mean(v), 2)) for k, v in by_reason.items()})

    def retimed(move):
        out = copy.deepcopy(rows)
        for row, old in zip(out, rows):
            keep = {}
            for r, o in zip(row["records"], old["records"]):
                if r["type"] == "translated":
                    keep[id(r)] = move(r, o)
            for r in row["records"]:
                if id(r) in keep:
                    shift = max(0.0, keep[id(r)])
                    for f in ("decision_audio_sec", "audio", "t", "committed_elapsed_sec", "translated_elapsed_sec"):
                        if isinstance(r.get(f), (int, float)):
                            r[f] -= shift
        return out

    def show(name, r):
        print(f"  {name:46s} audio {longyaal(r, target):6.0f}  with computing {longyaal(r, target, computation_aware=True):6.0f}")

    show("as run", rows)
    show("lines cut when first heard in full", retimed(lambda r, o: r["decision_audio_sec"] - early[id(o)] if id(o) in early else 0))
    show("only lines cut at a sentence end", retimed(lambda r, o: r["decision_audio_sec"] - early[id(o)] if id(o) in early and r["commit_reason"] == "dot" else 0))
    show("only lines cut at silence", retimed(lambda r, o: r["decision_audio_sec"] - early[id(o)] if id(o) in early and r["commit_reason"] == "vad" else 0))
    show("early drafts 0.5 s sooner", retimed(lambda r, o: 0.5 if r["commit_reason"] == "lcp" else 0))
    show("everything 0.5 s sooner", retimed(lambda r, o: 0.5))
