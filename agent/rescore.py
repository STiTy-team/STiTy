"""Score saved northstar whole-scene runs with one answer key and today's scorer. Numbers only, no text is printed.
usage: python agent/rescore.py KEY_RUN OUT_DIR NAME=RUN [NAME=RUN ...]   (env: bench; NO_COMET=1 skips COMET)
KEY_RUN gives the reference; runs of either translation direction may be mixed;
RUN may be RUN,RUN when the scenes were measured in two runs."""
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench.metrics import score  # noqa: E402
from bench.metrics.translation import translation_sentences  # noqa: E402

KEY = ("reference", "reference_translations", "reference_alignment", "reference_segmentation")
PARTS = {"all six": range(1, 7), "dev 1,2,5,6": (1, 2, 5, 6), "held-out 3,4": (3, 4)}


def rows_of(runs):
    return {r["id"]: r for run in runs.split(",") for r in map(json.loads, open(Path(run) / "items.jsonl"))}


key, out = rows_of(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
runs, wanted = {}, []
for arg in sys.argv[3:]:
    name, _, run = arg.partition("=")
    target = json.load(open(Path(run.split(",")[0]) / "summary.json"))["config"]["target"]
    rows = rows_of(run)
    for i, row in rows.items():
        assert abs(row["audio_sec"] - key[i]["audio_sec"]) < 0.01, (name, i)
        row.update({k: key[i][k] for k in KEY})
    sentences = {i: translation_sentences([row], target) for i, row in rows.items()}
    runs[name] = (target, rows, sentences)
    wanted += [s for i in rows for s in sentences[i]]

if not os.environ.get("NO_COMET"):
    (out / "sentences.json").write_text(json.dumps(wanted, ensure_ascii=False))
    code = "import json,sys; from pathlib import Path; from bench.metrics.comet.__main__ import sentence_scores as f; d=Path(sys.argv[1]); (d/'scores.json').write_text(json.dumps(f(json.loads((d/'sentences.json').read_text()))))"
    subprocess.run(["uv", "run", "--project", "bench/metrics/comet", "python", "-c", code, str(out.resolve())], cwd=ROOT, check=True, env={k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"})
    for s, value in zip(wanted, json.loads((out / "scores.json").read_text()), strict=True):
        s["comet"] = value

table = {}
for name, (target, rows, sentences) in runs.items():
    for part, scenes in PARTS.items():
        ids = [f"scene{n}" for n in scenes]
        if not set(ids) <= set(rows):
            continue
        metrics, _ = score.score_run([rows[i] for i in ids], target, "all")
        picked = [s for i in ids for s in sentences[i]]
        cell = {k: metrics.get(k) for k in ("wer", "cer", "lang_detect_accuracy", "longyaal_ms", "longyaal_ca_ms")}
        cell |= {"sentences": len(picked), "empty": sum(not s["mt"] for s in picked)}
        if picked and "comet" in picked[0]:
            cell["comet"] = mean(s["comet"] for s in picked)
        table[f"{target} | {part} | {name}"] = cell
for label in sorted(table):
    print(label, {k: round(v, 4) if isinstance(v, float) else v for k, v in table[label].items()})
json.dump(table, open(out / "table.json", "w"), indent=1)

if wanted and "comet" in wanted[0]:
    rng, names = random.Random(0), list(runs)
    for a in names:
        for b in names:
            if a >= b or runs[a][0] != runs[b][0]:
                continue
            pairs = [(x["comet"], y["comet"]) for i in key if i in runs[a][2] and i in runs[b][2] for x, y in zip(runs[a][2][i], runs[b][2][i], strict=True)]
            diffs = [y - x for x, y in pairs]
            boot = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
            print(f"COMET {b} minus {a} ({runs[a][0]}): {mean(diffs):+.4f} [{boot[50]:+.4f}, {boot[1949]:+.4f}] over {len(diffs)} sentences")
