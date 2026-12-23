"""Streaming transcripts against the same turns decoded alone, by what came before the turn.
usage: python agent/context_gap.py RUN [RUN ...] [--show N]"""
import json
import sys
from pathlib import Path

args = sys.argv[1:]
show = int(args[args.index("--show") + 1]) if "--show" in args else 0
runs = [a for a in args if "/" in a]
sys.argv = ["", str(Path(__file__).parent / "asrlab/front.jsonl")]
import contextlib, io  # noqa: E402,E401
with contextlib.redirect_stdout(io.StringIO()):
    from front_report import err, mean, miss, norm, rows, turns  # noqa: E402
alone = {r["id"]: r["out"]["raw"][0] for r in rows if r["context"] == 0}
order = sorted(turns.values(), key=lambda t: (t["group"], t["offset"]))
prev = {b["id"]: a for a, b in zip(order, order[1:]) if a["group"] == b["group"]}
cells = {}
for t in order:
    p, k = prev.get(t["id"]), t["group"][:-2]
    names = [k, f"{k} " + ("first" if p is None else "same language" if p["src_lang"] == t["src_lang"] else "new language")]
    names += [f"{k} {'guest' if 'guest' in t['tags'] else 'host'}"] + (["chaos quiet"] if "quiet" in t["tags"] else [])
    for n in names:
        cells.setdefault(n, []).append(t["id"])
heard = []
for run in runs:
    items = {i["id"]: i for i in map(json.loads, open(f"{run}/items.jsonl"))}
    said = {}
    for t in order:
        a, b = t["offset"], t["offset"] + t["duration"]
        said[t["id"]] = " ".join(x["original"] for x in items[t["group"]]["records"] if x["type"] == "transcribed" and a < x["decision_audio_sec"] < b + 12)
    heard.append(said)
scores = [{i: miss(norm(turns[i]["reference"]["transcript"]), norm(s[i])) for i in s} for s in heard]
print(f"{'':22s}   n  alone  after10s  " + "  ".join(f"stream{k}" for k in range(len(runs))))
for n, ids in sorted(cells.items()):
    print(f"{n:22s} {len(ids):3d}  {mean([err[i, 0]['raw'] for i in ids]):.3f}  {mean([err[i, 10]['raw'] for i in ids]):.3f}     " + "    ".join(f"{mean([s[i] for i in ids]):.3f}" for s in scores))
for i in sorted(alone, key=lambda i: err[i, 0]["raw"] - scores[-1][i])[:show]:
    print(f"\n{i} {turns[i]['tags']} alone {err[i, 0]['raw']:.2f} stream {scores[-1][i]:.2f}\n REF    {turns[i]['reference']['transcript'][:120]}\n ALONE  {alone[i][:120]}\n STREAM {heard[-1][i][:260]}")
