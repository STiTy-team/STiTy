#!/usr/bin/env python3
"""Screening summary for one base/candidate pair of item-level runs on the same dataset.

usage: python3 -I agent/sb/screen.py BASE CAND [--offline agent/ep/offline_v3_dev.jsonl] [--json OUT]

Prints COMET (sentences, paired bootstrap from agent/compare.py), WER per source language (paired bootstrap over
items), laal_ms, and the failure counters of agent/ep/rank.py (wrong script, false breaks, meaning) and
agent/count_dupes.py (duplicated units) for base and candidate.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_json(cmd):
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return json.loads(out.strip().splitlines()[-1])


def items(run):
    return {r["id"]: r for r in map(json.loads, open(Path(run) / "items.jsonl"))}


def wer_by_lang(base, cand, resamples=1000):
    b, c = items(base), items(cand)
    out = {}
    for lang in sorted({r["src_lang"] for r in b.values()}):
        ids = [i for i, r in b.items() if r["src_lang"] == lang and i in c and r.get("wer") is not None
               and c[i].get("wer") is not None]
        pairs = [(float(b[i]["wer"]), float(c[i]["wer"])) for i in ids]
        if not pairs:
            continue
        rng = random.Random(0)
        mean = lambda xs: sum(xs) / len(xs)
        delta = mean([y - x for x, y in pairs])
        boots = sorted(mean([y - x for x, y in (rng.choice(pairs) for _ in pairs)]) for _ in range(resamples))
        lo, hi = boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1]
        verdict = "worse" if lo > 0 else "better" if hi < 0 else "n.d."
        out[lang] = {"n": len(pairs), "base": round(mean([x for x, _ in pairs]), 4),
                     "delta": round(delta, 4), "ci95": [round(lo, 4), round(hi, 4)], "verdict": verdict}
    return out


def counters(run, offline):
    cmd = ["uv", "run", "--project", "bench", "python", "-I", "agent/ep/rank.py", str(run)]
    if offline:
        cmd += ["--offline", offline]
    rank = run_json(cmd)
    dup = run_json(["python3", "-I", "agent/count_dupes.py", str(run)])
    c = rank["counts"]
    return {"wrong_script": c.get("wrong_script", 0), "false_breaks": rank["false_breaks"],
            "meaning_asr": c.get("meaning_asr", 0), "meaning_mt": c.get("meaning_mt", 0),
            "omission": c.get("omission", 0), "dup_units": dup["dup"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--offline")
    ap.add_argument("--json")
    a = ap.parse_args()
    cmp = run_json(["python3", "-I", "agent/compare.py", a.base, a.cand])
    m = cmp["metrics"]
    pick = lambda k: {"n": m[k]["n"], "delta": round(m[k]["delta"], 4),
                      "ci95": [round(x, 4) for x in m[k]["ci95"]], "verdict": m[k]["verdict"]} if k in m else None
    g = cmp["guards"]
    res = {
        "base": a.base, "cand": a.cand,
        "comet": pick("comet"), "wer": pick("wer"), "wer_by_lang": wer_by_lang(a.base, a.cand),
        "laal_ms": pick("laal_ms"), "yaal_ms": pick("yaal_ms"),
        "counters": {"base": counters(a.base, a.offline), "cand": counters(a.cand, a.offline)},
        "guards": {k: g.get(k) for k in ("errored", "empty_transcription_output", "segments_per_item",
                                         "commit_reasons", "realtime_factor", "lang_detect_accuracy")},
    }
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    c = res["comet"]
    print(f"{Path(a.cand).name}")
    if c:
        print(f"  comet {c['delta']:+.4f} {c['ci95']} {c['verdict']} (n={c['n']})")
    print(f"  wer   {res['wer']['delta']:+.4f} {res['wer']['ci95']} {res['wer']['verdict']}; by lang " +
          "; ".join(f"{k} {v['base']}{v['delta']:+.4f} {v['ci95']} {v['verdict']}" for k, v in res["wer_by_lang"].items()))
    if res["laal_ms"]:
        print(f"  laal_ms {res['laal_ms']['delta']:+.0f} {res['laal_ms']['ci95']}")
    print(f"  counters base {res['counters']['base']}")
    print(f"  counters cand {res['counters']['cand']}")
    print(f"  seg/item {g.get('segments_per_item')} rtf {g.get('realtime_factor')} empty {g.get('empty_transcription_output')}")


if __name__ == "__main__":
    sys.exit(main())
