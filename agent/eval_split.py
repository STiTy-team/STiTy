"""Split ASR/MT error analysis: missing (deletions), misheard (substitutions), added (insertions),
and unspoken/lost line penalty (scored as 0.0 so dropping speech never looks like progress).

Usage:
  bench/.venv/bin/python agent/eval_split.py RUN_A [RUN_B] [--r2norm ...] [--show 15]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jiwer

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bench.metrics.common import basic, english, src_codes, translated  # noqa: E402
from bench.metrics.numbers import normalize_numbers  # noqa: E402
from bench.metrics import r2norm as r2norm_mod  # noqa: E402
from core.utils import langs  # noqa: E402


def _norm_row(row: dict, r2norm: str | None) -> tuple[str, str]:
    normalize = english if langs.norm_code(row.get("src_lang") or "") == "en" else basic
    if "ko" in src_codes(row):
        base = normalize
        normalize = lambda text, b=base: b(normalize_numbers(text))
    if r2norm:
        base = normalize
        use = r2norm_mod.parts(r2norm)
        normalize = lambda text, b=base, u=use: b(r2norm_mod.apply(text, u))
    return (
        normalize(row.get("reference") or "").strip(),
        normalize(row.get("transcription_output") or "").strip(),
    )


def _spoken_translation(row: dict) -> tuple[str, int, int]:
    """Return spoken translation text (excluding unclear/muted records), spoken count, unclear count."""
    recs = translated(row.get("records") or [])
    spoken_parts = []
    spoken_n, unclear_n = 0, 0
    for rec in recs:
        txt = (rec.get("translation") or "").strip()
        if not txt:
            continue
        if rec.get("unclear"):
            unclear_n += 1
        else:
            spoken_n += 1
            spoken_parts.append(txt)
    return " ".join(spoken_parts).strip(), spoken_n, unclear_n


def score_run(run_dir: Path, r2norm: str | None = None) -> dict:
    items_path = run_dir / "items.jsonl"
    if not items_path.is_file():
        raise FileNotFoundError(f"Missing {items_path}")
    rows = [json.loads(line) for line in items_path.open() if line.strip()]

    comet_path = run_dir / "comet_scores.jsonl"
    comet_in_path = run_dir / "comet_inputs.jsonl"
    raw_comet_vals: list[float] = []
    penalized_comet_vals: list[float] = []
    empty_mt_sents = 0
    if comet_path.is_file() and comet_in_path.is_file():
        scores = [json.loads(line) for line in comet_path.open() if line.strip()]
        inputs = [json.loads(line) for line in comet_in_path.open() if line.strip()]
        if len(scores) != len(inputs):
            raise ValueError(
                f"COMET alignment mismatch in {run_dir}: {len(scores)} scores vs {len(inputs)} inputs"
            )
        for sc, inp in zip(scores, inputs):
            val = sc.get("comet")
            if val is None:
                val = sc.get("score")
            if val is None:
                continue
            val = float(val)
            raw_comet_vals.append(val)
            if not (inp.get("mt") or "").strip():
                empty_mt_sents += 1
                penalized_comet_vals.append(0.0)
            else:
                penalized_comet_vals.append(val)

    total_ref_words = 0
    total_sub = 0
    total_del = 0
    total_ins = 0
    total_hits = 0
    lost_items = 0
    unspoken_items = 0
    unclear_recs = 0
    spoken_recs = 0
    per_item: dict[str, dict] = {}

    for idx, row in enumerate(rows):
        raw_id = row.get("id")
        iid = str(raw_id) if raw_id not in (None, "") else f"row_{idx}"
        if iid in per_item:
            iid = f"{iid}#{idx}"
        ref, hyp = _norm_row(row, r2norm)
        spoken_tr, sp_n, un_n = _spoken_translation(row)
        spoken_recs += sp_n
        unclear_recs += un_n
        is_lost = not hyp.strip()
        is_unspoken = not spoken_tr and bool(row.get("records"))
        if is_lost:
            lost_items += 1
        if is_unspoken:
            unspoken_items += 1
        if not ref:
            continue
        ref_words = ref.split()
        n_ref = len(ref_words)
        if not hyp:
            hits, subs, dels, ins = 0, 0, n_ref, 0
        else:
            out = jiwer.process_words(ref, hyp)
            hits, subs, dels, ins = out.hits, out.substitutions, out.deletions, out.insertions

        total_ref_words += n_ref
        total_hits += hits
        total_sub += subs
        total_del += dels
        total_ins += ins

        per_item[iid] = {
            "id": iid,
            "ref_words": n_ref,
            "missing": dels,
            "misheard": subs,
            "added": ins,
            "wer": (subs + dels + ins) / max(1, n_ref),
            "lost": is_lost,
            "unspoken": is_unspoken,
        }

    denom = max(1, total_ref_words)
    return {
        "run": str(run_dir),
        "n_items": len(per_item),
        "ref_words": total_ref_words,
        "wer": (total_sub + total_del + total_ins) / denom,
        "missing_rate": total_del / denom,
        "misheard_rate": total_sub / denom,
        "added_rate": total_ins / denom,
        "missing_words": total_del,
        "misheard_words": total_sub,
        "added_words": total_ins,
        "lost_items": lost_items,
        "unspoken_items": unspoken_items,
        "empty_mt_sents": empty_mt_sents,
        "spoken_records": spoken_recs,
        "unclear_records": unclear_recs,
        "comet_raw": sum(raw_comet_vals) / len(raw_comet_vals) if raw_comet_vals else None,
        "comet_penalized": (
            sum(penalized_comet_vals) / len(penalized_comet_vals) if penalized_comet_vals else None
        ),
        "per_item": per_item,
    }


def _fmt_summary(s: dict) -> str:
    c_raw = f"{s['comet_raw']:.4f}" if s["comet_raw"] is not None else "n/a"
    c_pen = f"{s['comet_penalized']:.4f}" if s["comet_penalized"] is not None else "n/a"
    return (
        f"items={s['n_items']} ref_words={s['ref_words']} | "
        f"WER={s['wer']:.4f} [missing={s['missing_rate']:.4f} ({s['missing_words']}), "
        f"misheard={s['misheard_rate']:.4f} ({s['misheard_words']}), "
        f"added={s['added_rate']:.4f} ({s['added_words']})] | "
        f"lost={s['lost_items']} unspoken={s['unspoken_items']} empty_mt={s['empty_mt_sents']} "
        f"unclear_recs={s['unclear_records']} | "
        f"COMET raw={c_raw} penalized(empty=0)={c_pen}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path, nargs="?")
    ap.add_argument("--r2norm", default=None)
    ap.add_argument("--show", type=int, default=10)
    args = ap.parse_args()

    a = score_run(args.run_a, args.r2norm)
    print(f"A: {_fmt_summary(a)}")
    if args.run_b is None:
        return
    b = score_run(args.run_b, args.r2norm)
    print(f"B: {_fmt_summary(b)}")
    print(
        f"DELTA (B - A): WER={b['wer'] - a['wer']:+.4f} "
        f"[missing={b['missing_rate'] - a['missing_rate']:+.4f} ({b['missing_words'] - a['missing_words']:+d}), "
        f"misheard={b['misheard_rate'] - a['misheard_rate']:+.4f} ({b['misheard_words'] - a['misheard_words']:+d}), "
        f"added={b['added_rate'] - a['added_rate']:+.4f} ({b['added_words'] - a['added_words']:+d})] | "
        f"lost={b['lost_items'] - a['lost_items']:+d} unspoken={b['unspoken_items'] - a['unspoken_items']:+d}"
    )
    if a["comet_penalized"] is not None and b["comet_penalized"] is not None:
        print(
            f"COMET DELTA: raw={b['comet_raw'] - a['comet_raw']:+.4f} | "
            f"penalized(empty=0)={b['comet_penalized'] - a['comet_penalized']:+.4f}"
        )
    common = sorted(set(a["per_item"]) & set(b["per_item"]))
    diffs = []
    for iid in common:
        ia, ib = a["per_item"][iid], b["per_item"][iid]
        dw = (ib["missing"] + ib["misheard"]) - (ia["missing"] + ia["misheard"])
        if dw != 0 or ia["unspoken"] != ib["unspoken"]:
            diffs.append((abs(dw) + (5 if ia["unspoken"] != ib["unspoken"] else 0), iid, ia, ib))
    diffs.sort(reverse=True)
    if diffs and args.show > 0:
        print(f"\nTop {min(args.show, len(diffs))} changed items (missing+misheard / unspoken):")
        for _, iid, ia, ib in diffs[: args.show]:
            print(
                f"  {iid}: miss {ia['missing']}->{ib['missing']} "
                f"misheard {ia['misheard']}->{ib['misheard']} "
                f"added {ia['added']}->{ib['added']} "
                f"unspoken {ia['unspoken']}->{ib['unspoken']}"
            )


if __name__ == "__main__":
    main()
