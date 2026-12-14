"""First-draft translation references for a YouTube set, plus a review sheet for a bilingual team member.

usage:
  # 1. after convert.py has written manifest.jsonl (it reports the gaps), draft the missing translations
  python -I agent/draft_refs.py draft $STITY_DATA_ROOT/<set> --url URL --model MODEL --key-env KEY_ENV \
      --usage agent/usage/translation_usage.jsonl --max-usd 2 [--dry-run]
  # writes <set>/review/draft.jsonl and <set>/review/review.tsv (columns: id, group, src_lang, tgt_lang,
  # source, draft, corrected). A bilingual team member fills `corrected` where the draft is wrong.
  # 2. turn the sheet into the jsonl convert.py takes (corrected text wins, empty means the draft stands)
  python -I agent/draft_refs.py collect $STITY_DATA_ROOT/<set>     # -> <set>/review/refs.jsonl, prints counts
  uv run python <set>/convert.py --name <set> --silver-refs <set>/review/refs.jsonl

Use a different model for drafts than the translator under test, or say in every report that the
references lean toward that model. Usage lines go to the same file as the bench's `api` translator,
so agent/spend.py counts them against the budget.
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

LANG_NAME = {"ko": "Korean", "en": "English"}


def chat(url: str, model: str, key: str, messages: list[dict]) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                 data=json.dumps({"model": model, "messages": messages,
                                                  "temperature": 0}).encode(),
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def todo(rows: list[dict], langs: list[str]) -> list[tuple[dict, str]]:
    return [(r, tgt) for r in rows for tgt in langs
            if tgt != r["src_lang"] and not r["reference"]["translations"].get(tgt)
            and not r.get("partial")]


def draft(args) -> None:
    rows = [json.loads(line) for line in (args.set / "manifest.jsonl").read_text().splitlines() if line.strip()]
    langs = sorted({r["src_lang"] for r in rows} | {"ko", "en"})
    jobs = todo(rows, langs)
    chars = sum(len(r["reference"]["transcript"]) for r, _ in jobs)
    est = chars / 2 * 4 / 1e6 * args.usd_per_mtok
    print(f"{len(jobs)} translations to draft, about {chars} source characters, estimated ${est:.2f} "
          f"at ${args.usd_per_mtok}/M tokens (prompt with context, reply)")
    if args.dry_run:
        return
    if est > args.max_usd:
        sys.exit(f"estimate ${est:.2f} is over --max-usd {args.max_usd}: ask the team before going on")
    key = os.environ.get(args.key_env) or sys.exit(f"{args.key_env} is not set")
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    out_dir = args.set / "review"
    out_dir.mkdir(exist_ok=True)
    done = {}
    draft_path = out_dir / "draft.jsonl"
    if draft_path.exists():
        for line in draft_path.read_text().splitlines():
            d = json.loads(line)
            done[(d["id"], d["tgt_lang"])] = d
    spent = 0.0
    with draft_path.open("a") as out, args.usage.open("a") as usage:
        for r, tgt in jobs:
            if (r["id"], tgt) in done:
                continue
            group = by_group[r["group"]]
            k = group.index(r)
            context = "\n".join(g["reference"]["transcript"] for g in group[max(0, k - 3):k])
            messages = [
                {"role": "system", "content":
                    f"You translate spoken conversation into natural spoken {LANG_NAME[tgt]}. Keep the speaker's "
                    "level of politeness, keep names as said, translate fillers only when they carry meaning. "
                    "Reply with the translation only."},
                {"role": "user", "content": (f"Earlier lines (context only):\n{context}\n\n" if context else "")
                    + f"Translate this {LANG_NAME.get(r['src_lang'], r['src_lang'])} line:\n"
                    + r["reference"]["transcript"]},
            ]
            resp = chat(args.url, args.model, key, messages)
            text = " ".join(resp["choices"][0]["message"]["content"].split())
            u = resp.get("usage") or {}
            cost = float((u.get("estimated_cost") or {}).get("amount") or u.get("cost") or 0)
            spent += cost
            usage.write(json.dumps({"t": time.time(), "model": args.model, "in": u.get("prompt_tokens"),
                                    "out": u.get("completion_tokens"), "cost": cost,
                                    "finish": resp["choices"][0].get("finish_reason"),
                                    "purpose": f"draft_refs {args.set.name}"}) + "\n")
            d = {"id": r["id"], "group": r["group"], "src_lang": r["src_lang"], "tgt_lang": tgt,
                 "source": r["reference"]["transcript"], "draft": text, "model": args.model}
            out.write(json.dumps(d, ensure_ascii=False) + "\n")
            done[(r["id"], tgt)] = d
            if spent > args.max_usd:
                sys.exit(f"spent ${spent:.2f}, over --max-usd: stopped; rerun resumes where it left off")
    with (out_dir / "review.tsv").open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "group", "src_lang", "tgt_lang", "source", "draft", "corrected"])
        for d in done.values():
            w.writerow([d["id"], d["group"], d["src_lang"], d["tgt_lang"], d["source"], d["draft"], ""])
    print(f"drafted {len(done)}; reported cost ${spent:.4f}; review sheet: {out_dir / 'review.tsv'}")


def collect(args) -> None:
    sheet = args.set / "review" / "review.tsv"
    refs: dict[str, dict] = {}
    corrected = 0
    with sheet.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            text = (row.get("corrected") or "").strip() or row["draft"]
            corrected += bool((row.get("corrected") or "").strip())
            refs.setdefault(row["id"], {})[row["tgt_lang"]] = text
    out = args.set / "review" / "refs.jsonl"
    out.write_text("".join(json.dumps({"id": i, "translations": t}, ensure_ascii=False) + "\n"
                           for i, t in refs.items()))
    n = sum(len(t) for t in refs.values())
    print(json.dumps({"references": n, "corrected_by_a_person": corrected,
                      "status": "human-checked" if args.checked else "draft (not yet checked by a person)",
                      "out": str(out)}))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
d = sub.add_parser("draft")
d.add_argument("set", type=Path)
d.add_argument("--url", required=True)
d.add_argument("--model", required=True)
d.add_argument("--key-env", required=True)
d.add_argument("--usage", type=Path, required=True)
d.add_argument("--max-usd", type=float, required=True)
d.add_argument("--usd-per-mtok", type=float, default=1.0, help="blended price, from the provider's list")
d.add_argument("--dry-run", action="store_true")
c = sub.add_parser("collect")
c.add_argument("set", type=Path)
c.add_argument("--checked", action="store_true", help="a bilingual team member went through the whole sheet")
args = ap.parse_args()
draft(args) if args.cmd == "draft" else collect(args)
