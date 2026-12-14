"""Failure taxonomy for one bench run: where quality and latency are lost, with item ids.

usage: python -I agent/diagnose.py RUN_DIR [--top 10] [--json out.json] [--ids splits.json:dev_ids]
--ids keeps only those items (and their events), so held-out items never reach the output.
Reads items.jsonl (records + per-item scores) and events.jsonl (timing lanes, tagged logs).
failure_ranking orders failure categories by impact (affected items weighted by their BLEU deficit):
work on the top of that list first, after reading its cases by hand.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

TTS_EN_WORDS_PER_SEC = 2.7
TTS_KO_CHARS_PER_SEC = 6.5


def jsonl(path: Path):
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def words(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


def repeated_ngram(text: str, n: int = 3) -> bool:
    w = words(text)
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return len(grams) != len(set(grams))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--ids", help="file.json:key, a list of item ids to keep")
    args = ap.parse_args()

    keep = None
    if args.ids:
        path, key = args.ids.rsplit(":", 1)
        keep = set(json.loads(Path(path).read_text())[key])
    rows = [r for r in jsonl(args.run / "items.jsonl") if keep is None or r["id"] in keep]
    ok = [r for r in rows if r.get("status") == "ok"]
    out = {"run": str(args.run), "items": len(rows), "errored": len(rows) - len(ok)}
    issues = defaultdict(list)

    seg_words, reasons_by_len, revisions = [], Counter(), Counter()
    for r in ok:
        ref, hyp = r.get("reference") or "", r.get("transcription_output") or ""
        recs = r.get("records") or []
        commits = [x for x in recs if x["type"] == "transcribed"]
        trans = [x for x in recs if x["type"] == "translated"]
        if not hyp.strip():
            issues["empty_output"].append(r["id"])
        if ref and hyp:
            ratio = len(words(hyp)) / max(1, len(words(ref)))
            if ratio > 1.25:
                issues["overlong_output(dup/hallucination)"].append(r["id"])
            elif ratio < 0.8:
                issues["short_output(dropped speech)"].append(r["id"])
        if repeated_ngram(hyp) and not repeated_ngram(ref):
            issues["repeated_3gram_not_in_ref"].append(r["id"])
        if any(not (x.get("translation") or "").strip() for x in trans if (x.get("original") or "").strip()):
            issues["commit_with_empty_translation"].append(r["id"])
        for x in commits:
            n = len(words(x["original"]))
            seg_words.append(n)
            reasons_by_len[(x["commit_reason"], "<=3w" if n <= 3 else ">3w")] += 1
        shown = ""
        for x in recs:
            if x["type"] == "partial":
                text = x.get("text") or ""
                if shown and text and not text.startswith(shown):
                    revisions[r["id"]] += 1
                shown = text
            elif x["type"] == "transcribed":
                shown = ""
        if r.get("wer") is not None and r["wer"] >= 0.5:
            issues["wer>=0.5"].append(r["id"])

    tts_lag = []
    for r in ok:
        free, end = 0.0, 0.0
        for x in r.get("records") or []:
            if x["type"] != "translated" or not (x.get("translation") or "").strip():
                continue
            text = x["translation"]
            speak = (len(re.sub(r"\s", "", text)) / TTS_KO_CHARS_PER_SEC if x.get("target_lang") == "ko"
                     else len(words(text)) / TTS_EN_WORDS_PER_SEC)
            ready = x.get("audio") or x.get("decision_audio_sec") or 0.0
            free = max(free, ready) + speak
            end = max(end, ready)
        if end:
            tts_lag.append(free - end)
    out["tts_backlog_at_last_commit_sec"] = {"note": "estimate: speech rate constants, not a TTS model",
                                             "p50": pct(tts_lag, 0.5), "p90": pct(tts_lag, 0.9),
                                             "max": max(tts_lag) if tts_lag else None}

    bleu = {r["id"]: r.get("sentence_bleu") for r in ok}
    ranking = []
    for name, ids in issues.items():
        loss = sum((100 - bleu[i]) / 100 if bleu.get(i) is not None else 1.0 for i in ids)
        ranking.append({"category": name, "items": len(ids), "impact": round(loss, 2)})
    out["failure_ranking"] = sorted(ranking, key=lambda x: -x["impact"])

    out["segment_words"] = {"n": len(seg_words), "mean": mean(seg_words) if seg_words else None,
                            "p10": pct(seg_words, 0.1), "share_<=3_words":
                            (sum(n <= 3 for n in seg_words) / len(seg_words)) if seg_words else None}
    churn = [revisions[r["id"]] / max(1, len(words(r.get("transcription_output")))) for r in ok]
    out["partial_rewrites_per_output_word"] = {"mean": mean(churn) if churn else None,
                                               "worst": [i for i, _ in revisions.most_common(args.top)]}
    out["commits_by_reason_and_length"] = {f"{a}/{b}": c for (a, b), c in sorted(reasons_by_len.items())}

    lanes, log_tags, drop_rules, translate_gap = defaultdict(list), Counter(), Counter(), []
    for e in jsonl(args.run / "events.jsonl"):
        if keep is not None and e.get("item") not in keep:
            continue
        if e.get("type") == "timing" and "dur" in e:
            lanes[e["tag"]].append(e["dur"])
        elif e.get("type") == "log" and e.get("tag"):
            log_tags[(e["level"], e["tag"])] += 1
            if e["tag"] == "DROP":
                m = re.search(r"rule=([\w-]+)", e.get("msg", ""))
                drop_rules[m.group(1) if m else "?"] += 1
        elif e.get("type") == "translated" and e.get("translated_elapsed_sec") is not None:
            translate_gap.append(e["translated_elapsed_sec"] - e["committed_elapsed_sec"])
    out["timing_lanes_sec"] = {tag: {"n": len(d), "p50": median(d), "p90": pct(d, 0.9), "sum": sum(d)}
                               for tag, d in sorted(lanes.items())}
    out["commit_to_translation_sec"] = {"p50": pct(translate_gap, 0.5), "p90": pct(translate_gap, 0.9)}
    out["log_tags"] = {f"{lvl}:{tag}": c for (lvl, tag), c in log_tags.most_common(30)}
    out["drop_rules"] = dict(drop_rules)

    worst = sorted((r for r in ok if r.get("sentence_bleu") is not None), key=lambda r: r["sentence_bleu"])
    def mt(r):
        return " ".join(x.get("translation") or "" for x in r.get("records") or [] if x["type"] == "translated")
    out["worst_bleu_items"] = [{"id": r["id"], "bleu": round(r["sentence_bleu"], 1), "wer": r.get("wer"),
                                "asr": (r.get("transcription_output") or "")[:120],
                                "src_ref": (r.get("reference") or "")[:120], "mt": mt(r)[:120],
                                "mt_ref": " | ".join((r.get("reference_translations") or {}).values())[:120]}
                               for r in worst[: args.top]]
    out["issues"] = {k: {"count": len(v), "examples": v[: args.top]} for k, v in
                     sorted(issues.items(), key=lambda kv: -len(kv[1]))}
    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        args.json.write_text(text)


if __name__ == "__main__":
    main()
