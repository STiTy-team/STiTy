"""Split a dataset config into a tuning split and a held-out split by item id, deterministically.

usage: python -I agent/make_split.py BASE_DATASET_YML FULL_RUN_DIR [--by item|group] [--dev-share 0.6] [--max-dev 60]
--by group keeps whole groups (northstar scenes, YouTube videos) on one side, so a speaker's or a scene's
context never leaks from the tuning split into the held-out split. Use it for conversational data.
FULL_RUN_DIR must be an item-level run (longform: false), so items.jsonl lists item ids with their group.
Writes configs/datasets/<base>_dev.yml and <base>_test.yml next to the base config (names follow the
repo's naming words: <corpus_direction[_condition]>_dev / _test). The ids come from a finished full run
of the base config, so the split works for any dataset the bench can read.
The same id always lands in the same split (sha1 of the id), so adding datasets never reshuffles.
"""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("base", type=Path)
ap.add_argument("run", type=Path)
ap.add_argument("--dev-share", type=float, default=0.6)
ap.add_argument("--max-dev", type=int, default=60)
ap.add_argument("--by", choices=["item", "group"], default="item")
args = ap.parse_args()

base = yaml.safe_load(args.base.read_text())
rows = [json.loads(line) for line in (args.run / "items.jsonl").read_text().splitlines() if line.strip()]
ids = [r["id"] for r in rows]
unit = {r["id"]: (r.get("group") or r["id"]) if args.by == "group" else r["id"] for r in rows}
bucket = lambda i: int(hashlib.sha1(unit[i].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF  # noqa: E731
dev = [i for i in ids if bucket(i) < args.dev_share]
if args.by == "item":
    dev = sorted(dev, key=bucket)[: args.max_dev]
test = [i for i in ids if bucket(i) >= args.dev_share]
if not dev or not test:
    raise SystemExit(f"split left one side empty ({len(dev)} dev, {len(test)} test): change --dev-share")
for suffix, chosen, note in (("dev", dev, "tuning split: the loop may look at these items"),
                             ("test", test, "held-out split: confirm only, never inspect items to tune")):
    cfg = json.loads(json.dumps(base))
    cfg.setdefault("meta", {})
    cfg["meta"]["description"] = f"{base.get('meta', {}).get('description', args.base.stem)} ({note})"
    cfg["meta"]["tags"] = sorted(set(cfg["meta"].get("tags", [])) | {"subset", suffix})
    cfg["dataset"].pop("limit", None)
    cfg["dataset"].pop("pick", None)
    cfg["dataset"]["ids"] = sorted(chosen)
    out = args.base.with_name(f"{args.base.stem}_{suffix}.yml")
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(out, len(chosen))
