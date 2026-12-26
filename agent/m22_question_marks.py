"""Count Korean sentence ends where the reference and our transcript disagree on '?', with the translation shown."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

MAIN = Path("/home/hyoungjoojin/Desktop/projects/skkai/STiTy")
DATA = MAIN.parent / "datasets"
DEV = {
    "northstar-260928": {"scene1", "scene2", "scene5", "scene6"},
    "northstar-v3": {"8oL03cm1kMc", "Ux-TMWnmntM", "K4arBf38sHs", "iYlfxC9AubA"},
}
RUNS = {
    "ns cloud": "1227-000926-RT-M15-CLOUD-V2",
    "ns local": "1226-234920-RT-M15-LOCAL-V2",
    "v3 cloud": "1226-162315-EXP143-CLD40-V3DEV-fast",
    "chaos cloud": "1226-110525-EXP140-SPK-CHAOS-fast",
}
HANGUL = re.compile(r"[가-힣]")
QUESTION = "?？"
STOP = ".。!！…"


def allowed(dataset: str, group: str) -> bool:
    if dataset.startswith("northstar-chaos"):
        return True
    return group in DEV[dataset]


def chars_with_marks(text: str) -> tuple[list[str], list[str], list[int]]:
    chars, marks, positions = [], [], []
    for i, ch in enumerate(text):
        if ch.isalnum():
            chars.append(ch.lower())
            marks.append("")
            positions.append(i)
        elif chars and ch in QUESTION:
            marks[-1] = "?"
        elif chars and ch in STOP and marks[-1] != "?":
            marks[-1] = "."
        elif chars and ch == "," and not marks[-1]:
            marks[-1] = ","
    return chars, marks, positions


def align(ref: list[str], hyp: list[str]) -> np.ndarray:
    """Index into hyp of each matched or substituted reference character, -1 where deleted."""
    n, m = len(ref), len(hyp)
    code = {c: i for i, c in enumerate(set(ref) | set(hyp))}
    h = np.array([code[c] for c in hyp])
    cost = np.arange(m + 1, dtype=np.int32)
    back = np.zeros((n + 1, m + 1), dtype=np.uint8)
    back[0, 1:] = 2
    offsets = np.arange(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        sub = cost[:-1] + 2 * (h != code[ref[i - 1]])
        up = cost + 1
        best = up.copy()
        best[1:] = np.minimum(best[1:], sub)
        run = np.minimum.accumulate(best - offsets) + offsets
        back[i] = 1
        back[i, 1:][sub == run[1:]] = 0
        back[i][(run < best)] = 2
        cost = run
    out = np.full(n, -1)
    i, j = n, m
    while i > 0:
        step = back[i, j]
        if step == 0 and j > 0:
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif step == 2:
            j -= 1
        else:
            i -= 1
    return out


def lines_of(item: dict) -> list[dict]:
    records = item["records"]
    translated = [r for r in records if r["type"] == "translated"]
    return translated or [r for r in records if r["type"] == "transcribed"]


def reference_of(row: dict) -> str:
    return row["reference"]["transcript"]


def compare(dataset: str, run: str) -> tuple[Counter, list[dict]]:
    manifest = [json.loads(l) for l in (DATA / dataset / "manifest.jsonl").open()]
    items = [json.loads(l) for l in (MAIN / "agent/runs" / run / "items.jsonl").open()]
    counts, rows = Counter(), []
    for item in items:
        if not allowed(dataset, item["id"]):
            raise SystemExit(f"held-out item {item['id']} in {run}")
        turns = sorted((r for r in manifest if r["group"] == item["id"]), key=lambda r: r["offset"])
        r_chars, r_marks, r_turn, r_pos = [], [], [], []
        for t, row in enumerate(turns):
            c, k, p = chars_with_marks(reference_of(row))
            r_chars += c
            r_marks += k
            r_turn += [t] * len(c)
            r_pos += p
        h_chars, h_marks, h_line, h_pos = [], [], [], []
        lines = lines_of(item)
        for n, line in enumerate(lines):
            c, k, p = chars_with_marks(line["original"])
            h_chars += c
            h_marks += k
            h_line += [n] * len(c)
            h_pos += p
        mapped = align(r_chars, h_chars)
        inverse = {int(j): i for i, j in enumerate(mapped) if j >= 0}

        def ref_sentence(i: int) -> str:
            text, end = reference_of(turns[r_turn[i]]), r_pos[i]
            start = max((m.end() for m in re.finditer(r"[.?!…]+\s*", text[:end])), default=0)
            return text[start : end + 2]

        def add(kind: str, i: int, j: int) -> None:
            line = lines[h_line[j]]
            nxt = lines[h_line[j] + 1]["translation"] if h_line[j] + 1 < len(lines) and "translation" in line else ""
            rows.append({
                "kind": kind, "item": item["id"], "ref": ref_sentence(i),
                "ref_translation": (turns[r_turn[i]]["reference"].get("translations") or {}).get("en", ""),
                "hyp": line["original"], "translation": line.get("translation", ""), "next_translation": nxt,
                "audio": line.get("decision_audio_sec"),
            })

        for i, ch in enumerate(r_chars):
            if not HANGUL.match(ch) or r_marks[i] not in ("?", "."):
                continue
            near = [int(mapped[k]) for k in range(max(0, i - 1), min(len(r_chars), i + 1)) if mapped[k] >= 0]
            want = r_marks[i]
            if not near or sum(mapped[k] >= 0 and r_chars[k] == h_chars[mapped[k]] for k in range(max(0, i - 4), i + 1)) < 2:
                counts[f"ref {want} | not recognised"] += 1
                if want == "?":
                    rows.append({"kind": "Q not recognised", "item": item["id"], "ref": ref_sentence(i)})
                continue
            j = near[-1]
            window = [h_marks[k] for k in range(max(0, j - 1), min(len(h_marks), j + 3))]
            got = "?" if "?" in window else (h_marks[j] or next((w for w in window if w), "") or "none")
            counts[f"ref {want} | ours {got}"] += 1
            if want == "?" and got != "?":
                add("Q lost", i, j)
            if want == "." and got == "?":
                add("Q invented", i, j)
        for j, ch in enumerate(h_chars):
            if h_marks[j] == "?" and HANGUL.match(ch):
                counts["our ? total"] += 1
                i = inverse.get(j)
                if i is None:
                    counts["our ? on inserted text"] += 1
                elif not any(r_marks[k] for k in range(max(0, i - 2), min(len(r_marks), i + 3))):
                    counts["our ? mid reference sentence"] += 1
                    add("Q invented mid-sentence", i, j)
    return counts, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    dump = {}
    for name, run in RUNS.items():
        dataset = json.loads((MAIN / "agent/runs" / run / "summary.json").read_text())["dataset"]["name"]
        counts, rows = compare(dataset, run)
        dump[name] = {"run": run, "counts": counts, "rows": rows}
        print(f"\n===== {name} ({run})")
        for key, value in sorted(counts.items()):
            print(f"  {key}: {value}")
        for row in rows:
            print(f"- [{row['kind']}] {row['item']} ref: {row['ref']}")
            if "hyp" in row:
                print(f"    ours: {row['hyp']}\n    mt:   {row['translation']}  || next: {row['next_translation'][:70]}\n    want: {row['ref_translation'][:200]}")
    if args.out:
        args.out.write_text(json.dumps(dump, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
