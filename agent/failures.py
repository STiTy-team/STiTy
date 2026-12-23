"""Bad turns of a streaming chaos run, sorted by how they failed.
usage: python agent/failures.py RUN [--group NAME] [--min 0.3]"""
import contextlib
import io
import json
import sys
from pathlib import Path

args = sys.argv[1:]
only = args[args.index("--group") + 1] if "--group" in args else None
low = float(args[args.index("--min") + 1]) if "--min" in args else 0.3
run = args[0]
sys.argv = ["", str(Path(__file__).parent / "asrlab/front.jsonl")]
with contextlib.redirect_stdout(io.StringIO()):
    from front_report import err, miss, norm, rows, turns  # noqa: E402
alone = {r["id"]: r["out"]["raw"] for r in rows if r["context"] == 0}
items = {i["id"]: i for i in map(json.loads, open(f"{run}/items.jsonl"))}
order = sorted((t for t in turns.values() if t["group"].startswith("chaos")), key=lambda t: (t["group"], t["offset"]))
groups, bad_chars, all_chars = {}, 0.0, 0
for i, t in enumerate(order):
    ref, a, b = norm(t["reference"]["transcript"]), t["offset"], t["offset"] + t["duration"]
    said = [x for x in items[t["group"]]["records"] if x["type"] == "transcribed" and a < x["decision_audio_sec"] < b + 12]
    e = miss(ref, norm(" ".join(x["original"] for x in said)))
    all_chars += len(ref)
    bad_chars += e * len(ref)
    if e < low:
        continue
    single = err[t["id"], 0]["raw"]
    near = [o for o in order[max(0, i - 2):i + 3] if o["group"] == t["group"] and o is not t]
    own = [x for x in said if x["decision_audio_sec"] < b + 4 and all(miss(norm(x["original"]), norm(o["reference"]["transcript"])) > 0.45 for o in near)]
    kind = ("skipped, readable alone" if not own else "misheard, readable alone") if single < low else ("skipped, unreadable alone" if not own else "misheard, unreadable alone")
    groups.setdefault(kind, []).append((e * len(ref), t, e, single, own))
print(f"{len(order)} turns, {bad_chars:.0f} of {all_chars} characters lost ({bad_chars / all_chars:.3f})")
for kind, v in sorted(groups.items(), key=lambda g: -sum(x[0] for x in g[1])):
    print(f"{kind:28s} {len(v):3d} turns  {sum(x[0] for x in v):5.0f} characters  {sum(x[0] for x in v) / bad_chars:.0%} of the loss")
for kind, v in groups.items():
    if only and only != kind:
        continue
    print(f"\n#### {kind}")
    for _, t, e, single, own in sorted(v, key=lambda x: -x[0]):
        print(f"{t['id']} {t['src_lang']} {t['tags'][1:]} {t['scene']['snr_db']}dB{' room' if t['scene']['room'] else ''} {t['offset']:.1f}s live {e:.2f} alone {single:.2f}\n  REF   {t['reference']['transcript'][:110]}\n  ALONE {alone[t['id']][1] or 0:.2f} {alone[t['id']][0][:110]}\n  LIVE  " + " | ".join(f"{x.get('confidence')} {x['original'][:90]}" for x in own))
