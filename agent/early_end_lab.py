"""How safe is it to cut a sentence before all its words were heard three times? Dev runs only, no recognizer needed.
For each rule: how many sentences it would cut earlier, how much earlier, and how often the words differ from what was finally cut.
usage: python3 -I agent/early_end_lab.py RUN [RUN ...] [--show]"""
import json
import re
import sys

END = re.compile(r"[.?!。？！]$")
norm = lambda w: re.sub(r"[^\w]", "", w).lower()  # noqa: E731
join = lambda ws: "".join(map(norm, ws))  # noqa: E731

RULES = {}
for times in (1, 2):
    for after in (0, 1, 2):
        RULES[f"heard {times}x, {after}+ words after"] = (times, after)


def last_end(words, after, least=4):
    return max((i for i, w in enumerate(words, 1) if END.search(w) and i >= least and len(words) - i >= after), default=0)


runs = [a for a in sys.argv[1:] if a != "--show"]
for run in runs:
    rows = [json.loads(l) for l in open(run + "/items.jsonl")]
    print("==", run.split("/")[-1])
    for name, (times, after) in RULES.items():
        fired = wrong = punct = 0
        gain, bad = [], []
        for row in rows:
            rec = [r for r in row["records"] if r["type"] in ("partial", "transcribed")]
            history, done = [], -1.0
            for k, r in enumerate(rec):
                if r["type"] == "transcribed":
                    history = []
                    continue
                words = r["text"].split()
                history.append(words)
                if r["audio"] <= done or len(history) < times:
                    continue
                cut = last_end(words, after)
                if not cut or any(join(h[:cut]) != join(words[:cut]) or len(h) < cut or not END.search(h[cut - 1]) for h in history[-times:]):
                    continue
                final, t = "", None
                for x in rec[k + 1 :]:
                    if x["type"] == "transcribed":
                        final += join(x["original"].split())
                        if len(final) >= len(join(words[:cut])):
                            t = x["audio"]
                            break
                if t is None:
                    continue
                fired += 1
                done = t
                gain.append(t - r["audio"])
                if not final.startswith(join(words[:cut])):
                    wrong += 1
                    bad.append((row["id"], r["audio"], " ".join(words[:cut]), "|| FINAL", " ".join(x["original"] for x in rec[k + 1 :] if x["type"] == "transcribed")[: len(" ".join(words[:cut])) + 25]))
        print(f"  {name:26s} cuts {fired:4d}  words differ {wrong:3d} ({wrong / max(fired, 1):5.1%})  earlier by {sum(gain) / max(len(gain), 1):.2f} s")
        if "--show" in sys.argv and times == 2 and after == 1:
            print(*("     " + " ".join(map(str, b)) for b in bad), sep="\n")
