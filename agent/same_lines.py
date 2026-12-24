"""Are the recognizer's finished lines exactly the same in two runs? usage: python agent/same_lines.py BASE CAND"""
import json
import sys

KEYS = ("original", "language", "commit_reason", "decision_audio_sec", "confidence")


def lines(run):
    return {i["id"]: [tuple(r[k] for k in KEYS) for r in i["records"] if r["type"] == "transcribed"] for i in map(json.loads, open(run + "/items.jsonl"))}


def lost(run):
    return sum(r["type"] == "translated" and bool(r["original"]) and not r["translation"] for i in map(json.loads, open(run + "/items.jsonl")) for r in i["records"])


a, b = lines(sys.argv[1]), lines(sys.argv[2])
different = [(k, x, y) for k in a for x, y in zip(a[k], b[k]) if x != y]
print("scenes", len(a), "lines", sum(map(len, a.values())), sum(map(len, b.values())), "different", len(different), "| empty translations", lost(sys.argv[1]), lost(sys.argv[2]))
for d in different[:8]:
    print("  ", *d)
