"""Scores of one or two runs on northstar-field, split by situation. Sealed runs show situations only, never recordings.

usage (from the repo root): bench/.venv/bin/python agent/field/report.py DATASET_DIR RUN_DIR [OTHER_RUN_DIR]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.metrics.transcription import _transcripts  # noqa: E402

WORST = 15


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def meaning_by_row(rows, asked, got):
    out, k = defaultdict(list), 0
    for row in rows:
        for said in [s["transcript"] for s in row.get("reference_segmentation") or []] or [row["reference"]]:
            if k < len(asked) and asked[k]["src"] == said:
                out[row["id"]].append(got[k]["comet"])
                k += 1
    return out, k


def scores(run, tags):
    inputs, values = run / "comet_inputs.jsonl", run / "comet_scores.jsonl"
    asked = lines(inputs) if inputs.exists() and values.exists() else []
    got = lines(values) if asked else []
    rows = lines(run / "items.jsonl")
    meaning, used = meaning_by_row(rows, asked, got)
    if used != len(asked):
        raise SystemExit(f"{run}: placed {used} of {len(asked)} translation scores; fix the matching before trusting this table")
    out = {}
    for row in rows:
        tag = tags.get(row["id"]) or tags[row["group"]]
        pairs = _transcripts([row])
        one = {"stress": tag["stress"], "status": row["status"], "letters": 0, "missing": 0, "misheard": 0, "added": 0,
               "comet": meaning[row["id"]],
               "invented": len("".join((row.get("transcription_output") or "").split())) if not pairs else 0}
        for reference, heard in pairs:
            done = jiwer.process_characters("".join(reference.split()), "".join(heard.split()))
            one["letters"] += done.hits + done.substitutions + done.deletions
            one["missing"] += done.deletions
            one["misheard"] += done.substitutions
            one["added"] += done.insertions
        out[row["id"]] = one
    return out


def pooled(rows):
    letters = sum(r["letters"] for r in rows) or None
    meaning = [c for r in rows for c in r["comet"]]
    share = {k: sum(r[k] for r in rows) / letters if letters else None for k in ("missing", "misheard", "added")}
    return {"n": len(rows), "cer": sum(share.values()) if letters else None, **share,
            "comet": sum(meaning) / len(meaning) if meaning else None, "invented": sum(r["invented"] for r in rows)}


def show(name, runs):
    cells = []
    for got in runs:
        numbers = [f"{got[k]:.3f}" if got[k] is not None else "  -  " for k in ("cer", "missing", "misheard", "added", "comet")]
        cells.append(" ".join(numbers) + f" {got['invented']:5d}")
    print(f"{name:20} {runs[0]['n']:3}  " + "  |  ".join(cells))


def main():
    dataset, runs = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:4]]
    tags = {}
    for row in lines(dataset / "manifest.jsonl"):
        tags[row["id"]] = tags[row["group"]] = {"stress": row["stress"]}
    found = [scores(run, tags) for run in runs]
    if len(found) == 2 and set(found[0]) != set(found[1]):
        raise SystemExit("the two runs do not cover the same recordings")
    failed = [sum(r["status"] != "ok" for r in one.values()) for one in found]
    print("failed recordings:", failed)
    head = "  cer  miss  mish added comet invented"
    print(f"{'situation':20} {'n':>3}  " + "  |  ".join([head] * len(found)))
    for stress in sorted({r["stress"] for r in found[0].values()}):
        show(stress, [pooled([r for r in one.values() if r["stress"] == stress]) for one in found])
    show("ALL", [pooled(list(one.values())) for one in found])
    if "sealed" in dataset.resolve().name:
        return
    def harm(item):
        last = pooled([found[-1][item]])
        before = pooled([found[0][item]]) if len(found) == 2 else {"cer": 0, "invented": 0}
        return (last["cer"] or 0) - (before["cer"] or 0) + (last["invented"] - before["invented"]) / 100
    print("\nlargest losses against the first run:" if len(found) == 2 else "\nworst recordings:")
    for item in sorted(found[-1], key=harm, reverse=True)[:WORST]:
        show(item, [pooled([one[item]]) for one in found])


main()
