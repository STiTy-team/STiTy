"""Language labels and commit confidence of a streaming northstar-chaos run, each commit matched to the turn it overlaps.
usage: python agent/stream_gate.py RUN_DIR [--show N]"""
import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

run = Path(sys.argv[1])
show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
norm = lambda s: re.sub(r"[\W_]", "", s.lower())
turns = defaultdict(list)
for r in map(json.loads, open(Path(__file__).resolve().parents[2] / "datasets/northstar-chaos/manifest.jsonl")):
    turns[r["group"]].append(r)


def found(piece, text):
    return sum(b.size for b in SequenceMatcher(None, piece, text, autojunk=False).get_matching_blocks() if b.size > 1) / max(1, len(piece))


commits = []
for item in map(json.loads, open(run / "items.jsonl")):
    for x in item["records"]:
        if x["type"] != "transcribed" or not norm(x["original"]):
            continue
        near = [t for t in turns[item["id"]] if t["offset"] < x["decision_audio_sec"] and t["offset"] + t["duration"] > x["decision_audio_sec"] - 14]
        best = max(near, key=lambda t: found(norm(x["original"]), norm(t["reference"]["transcript"])), default=None)
        ok = found(norm(x["original"]), norm(best["reference"]["transcript"])) if best else 0.0
        commits.append({"group": item["id"], "kind": item["id"][:-2], "text": x["original"], "label": x["language"], "score": x.get("confidence"),
                        "ok": ok, "true": best["src_lang"] if best and ok >= .5 else None, "guest": bool(best and "guest" in best["tags"])})
for kind in ("calm", "chaos"):
    part = [c for c in commits if c["kind"] == kind]
    print(f"\n{kind}: {len(part)} commits, {sum(c['ok'] < .5 for c in part)} match nothing that was said")
    for guest in (False, True):
        known = [c for c in part if c["true"] and c["guest"] == guest]
        if known:
            print(f"  {'guest' if guest else 'host '} commits {len(known)}, right label {sum(c['label'] == c['true'] for c in known) / len(known):.0%}, wrong:",
                  Counter((c["true"], c["label"] or "none") for c in known if c["label"] != c["true"]).most_common(6))
    if any(c["score"] is not None for c in part):
        for cut in (-.15, -.2, -.25, -.3, -.4, -.5):
            low = [c for c in part if c["score"] is not None and c["score"] < cut]
            print(f"  gate {cut}: silences {sum(c['ok'] < .5 for c in low)} garbage, {sum(.5 <= c['ok'] < .8 for c in low)} partly right, {sum(c['ok'] >= .8 for c in low)} right")
if show:
    print("\nright commits a -0.3 gate would silence")
    for c in [c for c in commits if c["score"] is not None and c["score"] < -.3 and c["ok"] >= .8][:show]:
        print(f"  {c['score']:.2f} {c['group']} {c['label']}: {c['text'][:90]}")
    print("\ngarbage the gate keeps")
    for c in [c for c in commits if c["score"] is not None and c["score"] >= -.3 and c["ok"] < .5][:show]:
        print(f"  {c['score']:.2f} {c['group']} {c['label']}: {c['text'][:90]}")
    print("\ngarbage it silences")
    for c in [c for c in commits if c["score"] is not None and c["score"] < -.3 and c["ok"] < .5][:show]:
        print(f"  {c['score']:.2f} {c['group']} {c['label']}: {c['text'][:90]}")
