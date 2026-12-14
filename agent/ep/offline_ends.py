"""EP: one offline Cohere decode per item span in the item's own language (sentence-end oracle for rank.py).

usage (Cohere env): uv run --project core/components/transcription/cohere python agent/ep/offline_ends.py \
    RUN_DIR --out agent/ep/offline_<set>.jsonl [--ids file.json:key]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import offline_cohere as oc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids")
    args = ap.parse_args()
    rows = [json.loads(l) for l in (Path(args.run) / "items.jsonl").read_text().splitlines() if l.strip()]
    if args.ids:
        path, key = args.ids.rsplit(":", 1)
        ids = set(json.loads(Path(path).read_text())[key])
        rows = [r for r in rows if r["id"] in ids]
    out = Path(args.out)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    model = oc.worker.CohereModel("CohereLabs/cohere-transcribe-2.0-nano", None)
    with out.open("a") as f:
        for i, row in enumerate(rows):
            if row["id"] in done:
                continue
            audio = oc.load_span(row["audio"], row["offset"], row["duration_sec"])
            rec = {"id": row["id"], "words": oc.offline(model, audio, row["src_lang"])["words"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i + 1}/{len(rows)} {row['id']}", flush=True)


if __name__ == "__main__":
    main()
