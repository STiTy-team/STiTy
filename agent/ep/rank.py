"""EP: harm-ordered failure counts for one item-level run, and false sentence breaks at commit boundaries.

usage: python3 -I agent/ep/rank.py RUN_DIR [--ids splits.json:dev_ids] [--json OUT] [--cases OUT.jsonl]
                                   [--endpoint]   # also attribute each false break to an endpoint step (reads audio)

False sentence break: a boundary between two commits inside one item where the reference has no sentence end
(. ? ! or the end of the reference) within 2 characters of the aligned position; with --offline, the offline
decode of the same span (item language) must not end a sentence there either (subtitle references join
sentences with commas). Alignment is character level
on letters and digits only, so spacing and punctuation differences do not move it.
Endpoint attribution recomputes the worker's energy test (trailing_silence >= 0.6 s over the window from the
last stream start to the commit time, at the commit time or up to 0.3 s before it).
Categories (each item counted once per category):
  wrong_script     any committed word in a script neither configured language uses (spoken invented content)
  meaning_mt       sentence COMET < 0.65 with WER <= 0.25 (the transcript is fine, the spoken meaning is not)
  meaning_asr      sentence COMET < 0.65 with WER > 0.25
  omission         hypothesis has under 60% of the reference's letters
  duplicate        from agent/count_dupes.py (run separately)
  false_break      at least one false sentence break
"""
import argparse
import difflib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

END = set(".?!。？！")
COMET_BAD = 0.65
WER_OK = 0.25


def chars(text: str):
    out = []
    for i, c in enumerate(text):
        if c.isalnum():
            out.append((c.lower(), i))
    return out


def ref_end_flags(ref: str) -> list[bool]:
    cs = chars(ref)
    flags = []
    for k, (_, i) in enumerate(cs):
        nxt = cs[k + 1][1] if k + 1 < len(cs) else len(ref)
        flags.append(k + 1 == len(cs) or any(ch in END for ch in ref[i + 1 : nxt]))
    return flags


def wrong_script(text: str) -> bool:
    for c in text:
        if c.isalpha():
            name = unicodedata.name(c, "")
            if not (name.startswith("HANGUL") or name.startswith("LATIN")):
                return True
    return False


def breaks_against(commits: list[str], ref: str) -> list[int]:
    rc = chars(ref)
    if not rc:
        return []
    flags = ref_end_flags(ref)
    hyp, bounds = [], []
    for k, text in enumerate(commits):
        hyp += [c for c, _ in chars(text)]
        if k < len(commits) - 1:
            bounds.append(len(hyp))
    sm = difflib.SequenceMatcher(None, [c for c, _ in rc], hyp, autojunk=False)
    jmap = {}
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        for d in range(j2 - j1):
            jmap[j1 + d] = i1 + min(d, max(i2 - i1 - 1, 0)) if op != "insert" else max(i1 - 1, -1)
    out = []
    for k, b in enumerate(bounds):
        if b == 0 or b >= len(hyp):
            continue
        i = jmap.get(b - 1, -1)
        if i < 0 or i >= len(rc) - 1:
            continue
        if not any(flags[x] for x in range(max(0, i - 2), min(len(flags), i + 3))):
            out.append(k)
    return out


def trailing_silence(x, frame=0.03, thr_db=12.0, sr=16000):
    import numpy as np
    n = int(frame * sr)
    m = len(x) // n
    if m < 4:
        return 0.0
    energy = 10 * np.log10(np.mean(x[: m * n].reshape(m, n) ** 2, 1) + 1e-10)
    speech = energy > np.percentile(energy, 10) + thr_db
    if not speech.any():
        return 0.0
    return (m - 1 - np.flatnonzero(speech)[-1]) * frame


_audio = {}


def item_audio(row):
    import soundfile as sf
    path = row["audio"]
    if path not in _audio:
        _audio[path] = sf.read(path, dtype="float32")[0]
    a = _audio[path]
    off = int((row.get("offset") or 0) * 16000)
    return a[off : off + int(row["duration_sec"] * 16000) + 1]


def at_endpoint(audio, start, t):
    for back in (0.0, 0.1, 0.2, 0.3):
        e = int((t - back) * 16000)
        s = int(start * 16000)
        if e - s > 0 and trailing_silence(audio[s:e]) >= 0.6:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ids")
    ap.add_argument("--json")
    ap.add_argument("--cases")
    ap.add_argument("--endpoint", action="store_true")
    ap.add_argument("--per-group", help="write {group: false breaks} (scene or video) for agent/paired.py")
    ap.add_argument("--per-item", help="write {item: false breaks} for agent/paired.py")
    ap.add_argument("--offline", help="agent/ep/offline_ends.py output: a break also needs no sentence end there")
    a = ap.parse_args()
    offline = None
    if a.offline:
        offline = {}
        for l in open(a.offline):
            x = json.loads(l)
            offline[x["id"]] = " ".join(x["words"])
    run = Path(a.run)
    keep = None
    if a.ids:
        f, key = a.ids.split(":")
        keep = set(json.load(open(f))[key])
    rows = [json.loads(l) for l in open(run / "items.jsonl")]
    summary = json.loads((run / "summary.json").read_text())
    tgt = summary.get("config", {}).get("target") or "en"
    comet = {}
    ci = [json.loads(l) for l in open(run / "comet_inputs.jsonl")] if (run / "comet_inputs.jsonl").exists() else []
    cs = [json.loads(l) for l in open(run / "comet_scores.jsonl")] if (run / "comet_scores.jsonl").exists() else []
    by_src = {}
    for x, s in zip(ci, cs):
        by_src.setdefault(x["src"], []).append(s["comet"])
    for r in rows:
        if r.get("src_lang") != tgt and by_src.get(r["reference"]):
            comet[r["id"]] = by_src[r["reference"]].pop(0)
    counts, cases, per_group, per_item = Counter(), [], Counter(), {}
    fb_total = fb_endpoint = boundaries = 0
    for r in rows:
        if keep is not None and r["id"] not in keep:
            continue
        commits = [x for x in r["records"] if x["type"] == "translated"]
        texts = [x["original"] for x in commits]
        cats = []
        hyp = " ".join(texts)
        if wrong_script(hyp):
            cats.append("wrong_script")
        c = comet.get(r["id"])
        if c is not None and c < COMET_BAD:
            cats.append("meaning_mt" if (r.get("wer") or 0) <= WER_OK else "meaning_asr")
        if len(chars(hyp)) < 0.6 * len(chars(r["reference"])):
            cats.append("omission")
        fbs = breaks_against(texts, r["reference"])
        if offline is not None:
            off = offline.get(r["id"])
            fbs = [k for k in fbs if off is None or k in breaks_against(texts, off)]
        boundaries += max(len(texts) - 1, 0)
        per_group[r.get("group") or r["id"]] += len(fbs)
        per_item[r["id"]] = len(fbs)
        ep = []
        if fbs:
            cats.append("false_break")
            fb_total += len(fbs)
            if a.endpoint:
                audio = item_audio(r)
                starts = [0.0] + [x["audio"] for x in r["records"] if x["type"] == "speech"]
                for k in fbs:
                    t = commits[k]["decision_audio_sec"]
                    start = max([s for s in starts if s < t - 0.05], default=0.0)
                    ep.append(at_endpoint(audio, start, t))
                fb_endpoint += sum(ep)
        for cat in cats:
            counts[cat] += 1
        if cats:
            cases.append({"id": r["id"], "cats": cats, "comet": c, "wer": r.get("wer"), "false_breaks": fbs,
                          "endpoint": ep, "commits": [(x["commit_reason"], x["original"], x["translation"],
                                                       x["decision_audio_sec"]) for x in commits],
                          "ref": r["reference"], "ref_mt": (r.get("reference_translations") or {}).get(tgt)})
    n = sum(1 for r in rows if keep is None or r["id"] in keep)
    out = {"run": str(run), "items": n, "counts": dict(counts), "commit_boundaries": boundaries,
           "false_breaks": fb_total, "false_breaks_endpoint": fb_endpoint if a.endpoint else None,
           "meaning_items_with_false_break": sum(1 for x in cases if x["false_breaks"] and any(
               k.startswith("meaning") for k in x["cats"]))}
    print(json.dumps(out))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    if a.per_group:
        Path(a.per_group).write_text(json.dumps(dict(sorted(per_group.items()))))
    if a.per_item:
        Path(a.per_item).write_text(json.dumps(per_item))
    if a.cases:
        with open(a.cases, "w") as f:
            for x in cases:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
