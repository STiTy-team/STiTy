"""When the translation comes out, without aligning any text: the average time (audio clock) at which a word of a source line is
spoken, compared over source lines both runs share. Prints numbers only.
usage: python agent/emission_time.py BASE CAND"""
import json
import sys


def load(run):
    out = {}
    for item in map(json.loads, open(f"{run}/items.jsonl")):
        early, lines, seen = [], {}, {}
        for r in item["records"]:
            if r["type"] != "translated":
                continue
            words = len((r["translation"] or "").split())
            early.append((r["decision_audio_sec"], words))
            if r["original"]:
                n = seen[r["original"]] = seen.get(r["original"], 0) + 1
                total = sum(w for _, w in early)
                if total:
                    lines[r["original"], n] = (sum(t * w for t, w in early) / total, total)
                early = []
        out[item["id"]] = (lines, item.get("longyaal_ms"))
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
for k in a:
    both = [(a[k][0][s], b[k][0][s]) for s in a[k][0] if s in b[k][0]]
    diff = [y[0] - x[0] for x, y in both]
    moved = [d for d in diff if abs(d) > 0.05]
    words = sum(y[1] for _, y in both)
    print(f"{k[:12]:12s} lines {len(both):3d}  sooner {sum(d < 0 for d in moved):3d}  later {sum(d > 0 for d in moved):3d}  "
          f"mean change per word {1000 * sum(d * y[1] for d, (_, y) in zip(diff, both)) / words:+6.0f} ms  worst {max(diff):+.1f} s  "
          f"| LongYAAL {a[k][1]} -> {b[k][1]}")
