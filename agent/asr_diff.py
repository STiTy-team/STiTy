"""Transcript changes between two runs of the same dataset, with WER per language.
usage: python agent/asr_diff.py BASE_RUN CAND_RUN"""
import json
import re
import sys
from difflib import SequenceMatcher

a, b = ({r["id"]: r for r in map(json.loads, open(f"{d}/items.jsonl"))} for d in sys.argv[1:3])
for k in ("wer_by_lang", "cer_by_lang", "token_emission_ms", "lang_detect_accuracy"):
    print(k, *(json.load(open(f"{d}/summary.json"))["metrics"].get(k) for d in sys.argv[1:3]))
for i in a:
    x, y = a[i]["transcription_output"].split(), b[i]["transcription_output"].split()
    ops = [o for o in SequenceMatcher(None, x, y, autojunk=False).get_opcodes() if o[0] != "equal"]
    if ops:
        print(i, a[i]["src_lang"], "wer", round(a[i].get("wer") or 0, 3), "->", round(b[i].get("wer") or 0, 3),
              "| REF", a[i]["reference"][:120])
        for _, p, q, r, s in ops[:12]:
            print("    ", " ".join(x[p:q]) or "∅", "->", " ".join(y[r:s]) or "∅")
