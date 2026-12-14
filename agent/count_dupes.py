"""Count spoken units that repeat earlier units' content or translate the translator's background turn.

usage: python -I agent/count_dupes.py RUN_DIR [--ids splits.json:dev_ids|dev_scenes] [--window 3] [--min-ngrams 2]
          [--per-scene OUT.json] [--units OUT.jsonl] [--json OUT.json]

A unit is a `translated` record. Within one row (an item, or a whole scene in longform), unit i is flagged
`dup` when, against the translations of the previous --window units, either
  - its translation shares at least --min-ngrams word 3-grams with them (3-grams that also occur in the
    unit's own source text, as when an English source reaches the translator, do not count), or
  - at least 3 of its content words (stopwords and 1-2 letter words dropped, words cut to 5 letters so
    watch/watching match; digits kept) and at least 60% of them occur there (a paraphrased repeat),
unless the unit's own source repeats the earlier sources (character 3-gram overlap >= 0.5 with any of the
previous --window originals: then the speaker or the ASR repeated, which is a different failure).
The translator only ever sees earlier originals, so a translated unit that reproduces an earlier unit's
translation without its source saying it again has spoken that content twice.
Per-scene counts (the `session` of each record) feed agent/paired.py.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

WORD = re.compile(r"[\w']+", re.UNICODE)
STOP = set("""the and for are but not you your yours with this that these those there their them they then than
was were been being have has had having does did doing done will would shall should can could may might must
what which who whom whose when where why how all any both each few more most other some such only own same
very just also too now here from into onto over under again once about above below after before between out off
its it's i'm i'll i've i'd we're we've we'll you're you've you'll he's she's that's there's what's let's don't
didn't doesn't isn't aren't wasn't weren't can't won't wouldn't shouldn't couldn't haven't hasn't yes yeah okay
well please thank thanks right sure really just like get got going go come one our ours his her hers him she
because while so if or as at by of on in to up an a oh ah um uh hmm wow hey hello mr ms mrs""".split())


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text or "")]


def ngrams(tokens: list, n: int = 3) -> set:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def char_ngrams(text: str, n: int = 3) -> set:
    s = re.sub(r"\W+", "", (text or "").lower())
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def content(tokens: list[str]) -> set:
    return {w[:5] for w in tokens if w.isdigit() or (len(w) > 2 and w not in STOP)}


def source_repeats(original: str, earlier: list[str]) -> float:
    own = char_ngrams(original)
    if not own:
        return 0.0
    return max((len(own & char_ngrams(e)) / len(own) for e in earlier), default=0.0)


def flag_units(units: list[dict], window: int, min_ngrams: int) -> list[dict]:
    out = []
    for i, u in enumerate(units):
        prev = units[max(0, i - window) : i]
        tr = words(u.get("translation", ""))
        own_src = ngrams(words(u.get("original", "")))
        earlier = set().union(*(ngrams(words(p.get("translation", ""))) for p in prev)) if prev else set()
        repeated = (ngrams(tr) & earlier) - own_src
        own_words = content(tr) - content(words(u.get("original", "")))
        earlier_words = set().union(*(content(words(p.get("translation", ""))) for p in prev)) if prev else set()
        shared = own_words & earlier_words
        paraphrased = len(shared) >= 3 and len(shared) >= 0.6 * len(own_words)
        src_rep = source_repeats(u.get("original", ""), [p.get("original", "") for p in prev])
        dup = (len(repeated) >= min_ngrams or paraphrased) and src_rep < 0.5
        out.append({
            "session": u.get("session"), "item": u.get("item"), "audio": u.get("audio"),
            "original": u.get("original"), "translation": u.get("translation"),
            "prev": [p.get("translation") for p in prev], "repeated_3grams": len(repeated),
            "shared_content": sorted(shared), "content_words": len(own_words),
            "source_repeat": round(src_rep, 3), "words": len(tr), "dup": dup,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--ids")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--min-ngrams", type=int, default=2)
    ap.add_argument("--per-scene", type=Path)
    ap.add_argument("--units", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    keep = None
    if args.ids:
        path, key = args.ids.split(":")
        keep = set(json.loads(Path(path).read_text())[key])
    rows = [json.loads(line) for line in open(args.run / "items.jsonl")]
    units, per_scene, total = [], Counter(), Counter()
    for row in rows:
        if keep is not None and row["id"] not in keep:
            continue
        tr = [r for r in row["records"] if r["type"] == "translated"]
        flagged = flag_units(tr, args.window, args.min_ngrams)
        for f in flagged:
            scene = f["session"] or row.get("group") or row["id"]
            per_scene[scene] += f["dup"]
            total[scene] += 1
        units += flagged
    for scene in total:
        per_scene.setdefault(scene, 0)
    if args.units:
        args.units.write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units))
    if args.per_scene:
        args.per_scene.write_text(json.dumps(dict(sorted(per_scene.items()))))
    summary = {"run": str(args.run), "units": len(units), "dup": sum(u["dup"] for u in units),
               "per_scene": dict(sorted(per_scene.items())), "units_per_scene": dict(sorted(total.items())),
               "window": args.window, "min_ngrams": args.min_ngrams}
    if args.json:
        args.json.write_text(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
