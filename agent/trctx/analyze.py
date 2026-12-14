"""TR-CTX sweep table: duplicates (count_dupes, paired over scenes), COMET/WER (compare.py), length ratio.

usage: python -I agent/trctx/analyze.py OUT_DIR --ids KEY BASE_RUN label=RUN [label=RUN ...]
"""
import json
import re
import subprocess
import sys
from pathlib import Path

WORD = re.compile(r"[\w']+")
out_dir, ids_key, base, cands = Path(sys.argv[1]), sys.argv[3], sys.argv[4], sys.argv[5:]
out_dir.mkdir(parents=True, exist_ok=True)
ids = f"agent/splits_northstar.json:{ids_key}"


def run(*cmd) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def dupes(label: str, run_dir: str) -> dict:
    return json.loads(run("python3", "-I", "agent/count_dupes.py", run_dir, "--ids", ids,
                          "--per-scene", str(out_dir / f"dupes_{label}.json"),
                          "--units", str(out_dir / f"units_{label}.jsonl")))


def comet(run_dir: str) -> float:
    return round(json.loads((Path(run_dir) / "summary.json").read_text())["metrics"].get("comet") or 0, 4)


def length_ratio(run_dir: str) -> float:
    keep = set(json.load(open("agent/splits_northstar.json"))[ids_key])
    hyp = ref = 0
    for line in open(Path(run_dir) / "items.jsonl"):
        row = json.loads(line)
        if row["id"] not in keep:
            continue
        hyp += sum(len(WORD.findall(r.get("translation") or "")) for r in row["records"] if r["type"] == "translated")
        ref += len(WORD.findall((row.get("reference_translations") or {}).get("en") or ""))
    return round(hyp / max(1, ref), 4)


rows = []
b = dupes("base", base)
rows.append({"label": "base", "run": base, "dup": b["dup"], "units": b["units"], "per_scene": b["per_scene"],
             "length_ratio": length_ratio(base), "comet_abs": comet(base)})
for spec in cands:
    label, cand = spec.split("=", 1)
    d = dupes(label, cand)
    paired = json.loads(run("python3", "-I", "agent/paired.py", str(out_dir / "dupes_base.json"),
                            str(out_dir / f"dupes_{label}.json"), "--lower-is-better", "--name", "dup_units"))
    run("python3", "-I", "agent/compare.py", base, cand, "--json", str(out_dir / f"compare_{label}.json"))
    cmp = json.loads((out_dir / f"compare_{label}.json").read_text())
    rows.append({"label": label, "run": cand, "dup": d["dup"], "units": d["units"], "per_scene": d["per_scene"],
                 "dup_paired": paired, "comet": cmp["metrics"].get("comet"), "wer": cmp["metrics"].get("wer"),
                 "length_ratio": length_ratio(cand), "comet_abs": comet(cand), "guards": cmp["guards"]})
(out_dir / "table.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
for r in rows:
    c, w = r.get("comet") or {}, r.get("wer") or {}
    print(r["label"], f"dup {r['dup']}/{r['units']}", r["per_scene"], (r.get("dup_paired") or {}).get("ci95"),
          "comet", r["comet_abs"], c.get("delta"), c.get("ci95"), c.get("verdict"),
          "wer", w.get("delta"), w.get("verdict"), "len", r["length_ratio"])
