#!/usr/bin/env python3
"""Write reports/specs/<ID>.json for a screening-batch idea from agent/sb/screen.py --json outputs, then render it.

usage: python3 -I agent/sb/spec.py <spec-input.json>
input: {id, title, changes, why, expected, result, decision, next, pipeline_after, rows: [[label, screen.json], ...]}
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_PIPELINE = ["silero VAD (flush 800 ms)", "Cohere Nano streaming (lid, agreement 2, hop 1.0 s, endpoint off)",
                 "dot commit", "Hy-MT2 1.8B, no context"]


def ci(m):
    if not m:
        return "-"
    return f"{m['delta']:+.4f} [{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}] {m['verdict']}"


def row(label, path):
    s = json.loads((ROOT / path).read_text())
    wl = s["wer_by_lang"]
    cb, cc = s["counters"]["base"], s["counters"]["cand"]
    laal = s.get("laal_ms")
    return [label, ci(s["comet"]), ci(wl.get("en")), ci(wl.get("ko")),
            f"{laal['delta']:+.0f}" if laal else "-",
            f"{cb['wrong_script']}->{cc['wrong_script']}", f"{cb['dup_units']}->{cc['dup_units']}",
            f"{cb['false_breaks']}->{cc['false_breaks']}",
            f"{cb['meaning_asr'] + cb['meaning_mt']}->{cc['meaning_asr'] + cc['meaning_mt']}",
            f"{Path(s['cand']).name}"]


def main():
    spec_in = json.loads(Path(sys.argv[1]).read_text())
    rows = [row(label, path) for label, path in spec_in.pop("rows")]
    spec = {
        "date": "2026-12-15", "status": "done",
        "parent": "agent/main@1e3b6be3 (mainline asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0)",
        "pipeline_before": BASE_PIPELINE,
        "targets": [], **spec_in,
        "tables": [{
            "title": "Screen vs the mainline on the same data (fast pacing, item level; paired bootstrap 95% CI; "
                     "COMET over sentences in the dataset's direction, WER over items per source language; "
                     "counters: wrong-script items, duplicated units, false sentence breaks, items with "
                     "sentence COMET < 0.65). References: human (northstar script, v3 subtitles).",
            "header": ["data / direction", "COMET", "WER en", "WER ko", "laal ms (audio clock)", "wrong script",
                       "dup units", "false breaks", "meaning items", "run"],
            "rows": rows}] + spec_in.get("tables", []),
    }
    out = ROOT / "reports" / "specs" / f"{spec['id']}.json"
    out.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
    subprocess.run(["python3", "-I", "agent/make_report.py", str(out)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
