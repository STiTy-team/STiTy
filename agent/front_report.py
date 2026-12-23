"""Error of each front end: characters of the turn not found in the transcript (best matching stretch), capped at 1.
usage: python agent/front_report.py FILE.jsonl [--show NAME [--n N]]"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
turns = {t["id"]: t for t in map(json.loads, open(ROOT.parent / "datasets/northstar-chaos/manifest.jsonl"))}
rows = [json.loads(l) for l in open(sys.argv[1])]


def norm(s):
    return re.sub(r"[\W_]", "", s.lower())


def miss(ref, hyp):
    prev = [0] * (len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return min(1.0, min(prev) / max(1, len(ref)))


names = list(rows[0]["out"])
err = {(r["id"], r["context"]): {k: miss(norm(turns[r["id"]]["reference"]["transcript"]), norm(r["out"][k][0])) for k in names} for r in rows}
mean = lambda v: sum(v) / max(1, len(v))
for context in sorted({c for _, c in err}):
    ids = [i for i, c in err if c == context]
    cells = {"calm": [i for i in ids if i[:4] == "calm"], "chaos": [i for i in ids if i[:5] == "chaos"]}
    chaos = cells["chaos"]
    for tag in ("quiet", "overlap", "stutter"):
        cells[tag] = [i for i in chaos if tag in turns[i]["tags"]]
    for name, room in (("echo", True), ("no echo", False)):
        cells[name] = [i for i in chaos if turns[i]["scene"]["room"] == room and "quiet" not in turns[i]["tags"]]
    cells["echo 0dB"] = [i for i in cells["echo"] if turns[i]["scene"]["snr_db"] == 0]
    cells["regulars"] = [i for i in chaos if "guest" not in turns[i]["tags"]]
    cells["plain"] = [i for i in chaos if len(turns[i]["tags"]) == 1]
    for db in (0, 5, 10, 15):
        cells[f"{db}dB"] = [i for i in chaos if turns[i]["scene"]["snr_db"] == db]
    print(f"\ncontext {context:2d} s   " + " ".join(f"{k}({len(v)})".rjust(11) for k, v in cells.items()) + "   chaos vs raw, 95%")
    for k in names:
        diff, rng = [err[i, context][k] - err[i, context]["raw"] for i in chaos], random.Random(0)
        boot = sorted(mean(rng.choices(diff, k=len(diff))) for _ in range(1000)) if diff else [0] * 1000
        print(f"{k:14s}" + " ".join(f"{mean([err[i, context][k] for i in v]):11.3f}" for v in cells.values()) + f"   {mean(diff):+.3f} [{boot[25]:+.3f}, {boot[974]:+.3f}]")
if "--show" in sys.argv:
    k = sys.argv[sys.argv.index("--show") + 1]
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 8
    part = sorted((r for r in rows if r["id"][:5] == "chaos"), key=lambda r: err[r["id"], r["context"]][k] - err[r["id"], r["context"]]["raw"])
    for r in part[:n] + part[-n:]:
        e = err[r["id"], r["context"]]
        print(f"\n{r['id']} ctx{r['context']} {turns[r['id']]['tags']} {e['raw']:.2f} -> {e[k]:.2f}\n REF {turns[r['id']]['reference']['transcript'][:130]}\n RAW {r['out']['raw'][0][-200:]}\n NEW {r['out'][k][0][-200:]}")
