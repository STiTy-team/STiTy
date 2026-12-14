"""T3-V3 numbers only: compare.py for each pair, wrong-script words and duplicated units per video (paired.py).

usage: python3 -I agent/t3v3/analyze.py OUT_DIR label=RUN [label=RUN ...]   (first three labels: b0p, lid, ctx0)
Prints aggregates only; per-item text from the held-out videos is never printed.
"""
import json
import random
import statistics
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

WORD = re.compile(r"[\w']+")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
runs = dict(s.split("=", 1) for s in sys.argv[2:])
PAIRS = [("b0p", "lid"), ("lid", "ctx0"), ("b0p", "ctx0")]


def sh(*cmd) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def video(key: str) -> str:
    return key.rsplit("_", 1)[0] if re.search(r"_\d{4}$", key) else key


def per_video(counts: dict) -> dict:
    agg = Counter()
    for k, v in counts.items():
        agg[video(k)] += v
    return dict(sorted(agg.items()))


def length_ratio(run: str) -> float | None:
    s = json.loads((Path(run) / "summary.json").read_text())
    tgt = s.get("config", {}).get("target")
    hyp = ref = 0
    for line in open(Path(run) / "items.jsonl"):
        row = json.loads(line)
        r = (row.get("reference_translations") or {}).get(tgt)
        if not r or row.get("src_lang") == tgt:
            continue
        hyp += sum(len(WORD.findall(x.get("translation") or "")) for x in row["records"] if x["type"] == "translated")
        ref += len(WORD.findall(r))
    return round(hyp / ref, 4) if ref else None


stats = {}
for label, run in runs.items():
    wl = json.loads(sh("python3", "-I", "agent/wrong_lang.py", run, "--langs", "ko,en",
                       "--json", str(out / f"wl_{label}.json"), "--per-group", str(out / f"wlg_{label}.json")).splitlines()[0])
    (out / f"wlv_{label}.json").write_text(json.dumps(per_video(json.loads((out / f"wlg_{label}.json").read_text()))))
    du = json.loads(sh("python3", "-I", "agent/count_dupes.py", run, "--per-scene", str(out / f"dug_{label}.json"),
                       "--json", str(out / f"du_{label}.json")))
    (out / f"duv_{label}.json").write_text(json.dumps(per_video(du["per_scene"])))
    m = json.loads((Path(run) / "summary.json").read_text())["metrics"]
    stats[label] = {"run": run, "wrong_script_words": wl["wrong_script_words"], "wrong_script_items": wl["wrong_script_items"],
                    "label_accuracy": wl["label_accuracy"], "passthrough": wl["target_label_other_script_commits"],
                    "dup": du["dup"], "units": du["units"], "comet": m.get("comet"), "wer": m.get("wer"),
                    "wer_by_lang": m.get("wer_by_lang"), "lang_detect": m.get("lang_detect_accuracy"),
                    "length_ratio": length_ratio(run), "wl_per_video": json.loads((out / f"wlv_{label}.json").read_text()),
                    "dup_per_video": json.loads((out / f"duv_{label}.json").read_text())}
def wer_by_lang(a: str, b: str) -> dict:
    rows = {}
    for tag, run in (("a", a), ("b", b)):
        for line in open(Path(run) / "items.jsonl"):
            r = json.loads(line)
            if r.get("wer") is not None:
                rows.setdefault(r["id"], {"lang": r.get("src_lang")})[tag] = r["wer"]
    out = {}
    rng = random.Random(0)
    for lang in sorted({r["lang"] for r in rows.values()}):
        d = [r["b"] - r["a"] for r in rows.values() if r["lang"] == lang and "a" in r and "b" in r]
        boots = sorted(statistics.fmean(rng.choice(d) for _ in d) for _ in range(1000))
        lo, hi = boots[25], boots[974]
        out[lang] = {"n": len(d), "delta": round(statistics.fmean(d), 4), "ci95": [round(lo, 4), round(hi, 4)],
                     "verdict": "worse" if lo > 0 else "better" if hi < 0 else "no-difference"}
    return out


pairs = {}
for a, b in PAIRS:
    if a not in runs or b not in runs:
        continue
    key = f"{b}_vs_{a}"
    sh("python3", "-I", "agent/compare.py", runs[a], runs[b], "--json", str(out / f"compare_{key}.json"))
    cmp = json.loads((out / f"compare_{key}.json").read_text())
    p = {"comet": cmp["metrics"].get("comet"), "wer": cmp["metrics"].get("wer"), "cer": cmp["metrics"].get("cer"),
         "guards": cmp["guards"], "worse": [k for k, v in cmp["metrics"].items() if v["verdict"] == "worse"],
         "wer_by_lang": wer_by_lang(runs[a], runs[b])}
    for name, f in (("wrong_script", "wlv"), ("dup", "duv")):
        js = out / f"paired_{name}_{key}.json"
        sh("python3", "-I", "agent/paired.py", str(out / f"{f}_{a}.json"), str(out / f"{f}_{b}.json"),
           "--lower-is-better", "--name", name, "--json", str(js))
        p[name] = json.loads(js.read_text())
    pairs[key] = p
(out / "table.json").write_text(json.dumps({"runs": stats, "pairs": pairs}, indent=1, ensure_ascii=False))
for k, s in stats.items():
    print(k, {x: s[x] for x in ("comet", "wer", "lang_detect", "wrong_script_words", "passthrough", "dup", "units", "length_ratio")})
for k, p in pairs.items():
    c, w = p["comet"] or {}, p["wer"] or {}
    print(k, "COMET", c.get("n"), round(c.get("delta", 0), 4), [round(x, 4) for x in c.get("ci95", [0, 0])], c.get("verdict"),
          "| WER", round(w.get("delta", 0), 4), [round(x, 4) for x in w.get("ci95", [0, 0])], w.get("verdict"),
          "| worse:", p["worse"], "| wer/lang", p["wer_by_lang"], "| wrong", {x: p["wrong_script"].get(x) for x in ("delta", "ci95", "verdict")},
          "| dup", {x: p["dup"].get(x) for x in ("delta", "ci95", "verdict")})
