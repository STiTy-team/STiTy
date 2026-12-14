"""Item-by-item text identity between two bench runs: committed originals, translations, commit reasons,
decision audio times, segment counts, per-item WER/CER, per-sentence COMET, run-level text metrics.

usage: python3 -I agent/ds06/textdiff.py BASE_RUN CAND_RUN [--json OUT]
"""
import json
import sys
from pathlib import Path

TEXT_METRICS = ("comet", "wer", "cer", "bleu", "segments_per_item")


def items(run: Path) -> dict:
    out = {}
    for line in (run / "items.jsonl").read_text().splitlines():
        row = json.loads(line)
        segs = [
            (r["original"], r.get("translation"), r["commit_reason"], r.get("decision_audio_sec"))
            for r in row.get("records") or []
            if r.get("type") == "translated"
        ]
        out[row["id"]] = {
            "segments": segs,
            "transcription_output": row.get("transcription_output"),
            "wer": row.get("wer"),
            "cer": row.get("cer"),
        }
    return out


def comet(run: Path) -> list:
    path = run / "comet_scores.jsonl"
    return [json.loads(x)["comet"] for x in path.read_text().splitlines()] if path.exists() else []


def summary(run: Path) -> dict:
    s = json.loads((run / "summary.json").read_text())
    flat = {**s.get("counts", {}), **s.get("metrics", {})}
    return {k: v for k, v in flat.items() if any(m in k for m in TEXT_METRICS) or k == "commit_reasons"}


def main() -> None:
    base, cand = Path(sys.argv[1]), Path(sys.argv[2])
    a, b = items(base), items(cand)
    diffs = []
    for item_id in sorted(set(a) | set(b)):
        x, y = a.get(item_id), b.get(item_id)
        if x != y:
            diffs.append({"id": item_id, "base": x, "cand": y})
    ca, cb = comet(base), comet(cand)
    comet_diff = sum(1 for p, q in zip(ca, cb) if abs(p - q) > 1e-6) + abs(len(ca) - len(cb))
    sa, sb = summary(base), summary(cand)
    summary_diff = {k: [sa.get(k), sb.get(k)] for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k)}
    out = {
        "base": str(base), "cand": str(cand), "items": len(a), "items_differing": len(diffs),
        "segments_base": sum(len(v["segments"]) for v in a.values()),
        "segments_cand": sum(len(v["segments"]) for v in b.values()),
        "comet_sentences": [len(ca), len(cb)], "comet_sentences_differing": comet_diff,
        "summary_text_metric_diffs": summary_diff, "diffs": diffs,
    }
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "diffs"}, ensure_ascii=False, indent=1))
    for d in diffs:
        print("---", d["id"])
        for side in ("base", "cand"):
            print(f"  {side}:", json.dumps(d[side] and d[side]["segments"], ensure_ascii=False))


if __name__ == "__main__":
    main()
