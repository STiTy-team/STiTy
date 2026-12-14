"""AS-01 audit: streaming transcript vs offline Cohere decode of the same item span.

usage: python3 -I agent/as01_audit.py OFFLINE_JSONL RUN_DIR [RUN_DIR ...] --json out.json [--show N]

Words are compared after normalisation (lowercase, punctuation removed, Korean particles kept).
For every word run the streaming side lost (in offline, not in the committed text), the mechanism is
taken from the replay log of the same item, in this order:
  leading     the run starts at the first offline word (the ns_030 pattern)
  degenerate  a [DEGENERATE] drop happened in a step whose window covers the word's time
  hard_cut    a hard cut happened after the word's time
  flush_split the word sits within 1 s of a VAD flush (stream closed and restarted)
  endpoint    an endpoint step (all words accepted without agreement) committed around it
  tail        the run ends at the last offline word
  decode      none of the above: the streaming decodes simply heard it differently
"""
import argparse
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

COMPARATOR = "offline_vad"
PUNCT = re.compile(r"[^\w%]+", re.UNICODE)


def norm(words: list[str]) -> list[str]:
    out = []
    for w in words:
        w = PUNCT.sub("", w.lower())
        if w:
            out.append(w)
    return out


def norm_idx(words: list[str]) -> tuple[list[str], list[int]]:
    toks, idx = [], []
    for i, w in enumerate(words):
        w2 = PUNCT.sub("", w.lower())
        if w2:
            toks.append(w2)
            idx.append(i)
    return toks, idx


def edit(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def stream_side(run: Path, ids: set[str]) -> dict:
    out = {}
    for row in load_jsonl(run / "items.jsonl"):
        if row["id"] not in ids:
            continue
        commits = [r for r in row["records"] if r["type"] == "transcribed"]
        out[row["id"]] = {
            "text": " ".join(c["original"] for c in commits),
            "commits": [(c["commit_reason"], c["original"], c.get("audio")) for c in commits],
            "reference": row["reference"],
            "src_lang": row["src_lang"],
        }
    return out


def head_missing(ref: list[str], hyp: list[str]) -> bool:
    head = "".join(ref)[:2]
    return bool(head) and head not in "".join(hyp)[:8]


def word_time(off: dict, k: int) -> float | None:
    times = off.get("times")
    if not times or k >= len(times) or times[k] is None:
        return None
    return times[k][0]


def mechanism(start: int, end: int, n_off: int, t: float | None, events: list[dict]) -> str:
    if start == 0:
        return "leading"
    if t is not None:
        for e in events:
            if e["ev"] == "step" and e["degenerate"] and e["t"] - e["window_s"] <= t <= e["t"]:
                return "degenerate"
        for e in events:
            if e["ev"] == "hard_cut" and e["t"] >= t:
                return "hard_cut"
        for e in events:
            if e["ev"] == "flush" and abs(e["t"] - t) <= 1.0:
                return "flush_split"
        for e in events:
            if e["ev"] == "step" and e["endpoint"] and e["new_final"] and t - 1.0 <= e["t"] <= t + 2.0:
                return "endpoint"
    if end == n_off:
        return "tail"
    return "decode"


def audit(offline_row: dict, stream: dict) -> dict:
    off = offline_row[COMPARATOR]
    off_toks, off_idx = norm_idx(off["words"])
    st_toks = norm(stream["text"].split())
    ref_toks = norm(stream["reference"].split())
    lang_toks = norm(offline_row["offline_lang"]["words"])
    replay_toks = norm(offline_row["replay"]["text"].split())
    sm = difflib.SequenceMatcher(None, off_toks, st_toks, autojunk=False)
    lost_runs, added, dup, subst = [], 0, 0, 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op in ("delete", "replace") and i2 - i1 > (j2 - j1 if op == "replace" else 0):
            n = (i2 - i1) - (j2 - j1 if op == "replace" else 0)
            k = off_idx[i1] if i1 < len(off_idx) else None
            t = word_time(off, k) if k is not None else None
            lost_runs.append({
                "n": n, "at": i1, "time": t, "words": off_toks[i1:i2], "got": st_toks[j1:j2],
                "mech": mechanism(i1, i2, len(off_toks), t, offline_row["replay"]["events"]),
            })
        if op == "replace":
            subst += min(i2 - i1, j2 - j1)
        if op in ("insert", "replace") and j2 - j1 > (i2 - i1 if op == "replace" else 0):
            ins = st_toks[j1:j2]
            added += len(ins) - (i2 - i1 if op == "replace" else 0)
            ctx = set(st_toks[max(0, j1 - 4) : j1])
            dup += sum(1 for w in ins if w in ctx)
    events = offline_row["replay"]["events"]
    steps = [e for e in events if e["ev"] == "step"]
    return {
        "id": offline_row["id"],
        "src_lang": stream["src_lang"],
        "n_off": len(off_toks), "n_stream": len(st_toks), "n_ref": len(ref_toks),
        "lost": sum(r["n"] for r in lost_runs), "added": added, "duplicated": dup, "substituted": subst,
        "ref_first_word_missing_stream": head_missing(ref_toks, st_toks),
        "ref_first_word_missing_offline": head_missing(ref_toks, off_toks),
        "lost_runs": lost_runs,
        "wer_stream": edit(ref_toks, st_toks) / max(1, len(ref_toks)),
        "wer_offline_vad": edit(ref_toks, off_toks) / max(1, len(ref_toks)),
        "wer_offline_unk": edit(ref_toks, norm(offline_row["offline_unk"]["words"])) / max(1, len(ref_toks)),
        "offline_full_empty": not offline_row["offline_unk"]["words"],
        "wer_offline_lang": edit(ref_toks, lang_toks) / max(1, len(ref_toks)),
        "replay_matches_run": replay_toks == st_toks,
        "commit_reasons": Counter(c[0] for c in stream["commits"]),
        "endpoint_steps": sum(1 for e in steps if e["endpoint"]),
        "endpoint_commits": sum(1 for e in steps if e["endpoint"] and e["new_final"]),
        "hard_cuts": sum(1 for e in events if e["ev"] == "hard_cut"),
        "trims": sum(1 for e in steps if e["trimmed"]),
        "degenerate": sum(e["degenerate"] for e in steps),
        "offline_degenerate": int(offline_row["offline_unk"]["degenerate"]),
        "flushes": len(offline_row["flushes"]),
        "offline": " ".join(off["words"]), "offline_lang": " ".join(offline_row["offline_lang"]["words"]),
        "stream": stream["text"], "replay": offline_row["replay"]["text"], "reference": stream["reference"],
        "commits": stream["commits"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("offline")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", required=True)
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    offline = {r["id"]: r for r in load_jsonl(Path(args.offline))}
    result = {"offline": args.offline, "runs": {}}
    for run in args.runs:
        stream = stream_side(Path(run), set(offline))
        rows = [audit(offline[i], stream[i]) for i in sorted(stream)]
        mech = Counter()
        mech_runs = Counter()
        for r in rows:
            for lr in r["lost_runs"]:
                mech[lr["mech"]] += lr["n"]
                mech_runs[lr["mech"]] += 1
        tot = lambda k: sum(r[k] for r in rows)  # noqa: E731
        reasons = Counter()
        for r in rows:
            reasons.update(r["commit_reasons"])
        n = len(rows)
        result["runs"][run] = {
            "items": n,
            "words_offline": tot("n_off"), "words_stream": tot("n_stream"), "words_ref": tot("n_ref"),
            "lost": tot("lost"), "added": tot("added"), "duplicated": tot("duplicated"),
            "substituted": tot("substituted"),
            "ref_first_word_missing_stream": tot("ref_first_word_missing_stream"),
            "ref_first_word_missing_both": sum(1 for r in rows if r["ref_first_word_missing_stream"] and r["ref_first_word_missing_offline"]),
            "items_with_leading_loss": sum(1 for r in rows if any(l["mech"] == "leading" for l in r["lost_runs"])),
            "lost_by_mechanism": dict(mech.most_common()),
            "lost_runs_by_mechanism": dict(mech_runs.most_common()),
            "commit_reasons": dict(reasons),
            "endpoint_steps": tot("endpoint_steps"), "endpoint_commits": tot("endpoint_commits"),
            "hard_cuts": tot("hard_cuts"), "trims": tot("trims"),
            "degenerate_drops": tot("degenerate"), "offline_degenerate": tot("offline_degenerate"),
            "flushes": tot("flushes"),
            "replay_matches_run": sum(1 for r in rows if r["replay_matches_run"]),
            "mean_wer_stream": sum(r["wer_stream"] for r in rows) / max(1, n),
            "offline_full_empty": sum(1 for r in rows if r["offline_full_empty"]),
            "mean_wer_offline_vad": sum(r["wer_offline_vad"] for r in rows) / max(1, n),
            "mean_wer_offline_unk": sum(r["wer_offline_unk"] for r in rows) / max(1, n),
            "mean_wer_offline_lang": sum(r["wer_offline_lang"] for r in rows) / max(1, n),
            "worst": sorted(rows, key=lambda r: -r["lost"])[:15],
            "rows": rows,
        }
        s = result["runs"][run]
        print(f"== {run}: {n} items; offline {s['words_offline']} words, stream {s['words_stream']}, "
              f"lost {s['lost']}, added {s['added']} (dup {s['duplicated']})")
        print("   lost by mechanism:", s["lost_by_mechanism"], "runs:", s["lost_runs_by_mechanism"])
        print("   substituted:", s["substituted"], "ref first word missing in stream:",
              s["ref_first_word_missing_stream"], "(also offline:", s["ref_first_word_missing_both"], ")")
        print("   leading-loss items:", s["items_with_leading_loss"], "commit reasons:", s["commit_reasons"])
        print(f"   endpoint steps {s['endpoint_steps']} (committing {s['endpoint_commits']}), hard cuts "
              f"{s['hard_cuts']}, trims {s['trims']}, degenerate {s['degenerate_drops']} (offline "
              f"{s['offline_degenerate']}), flushes {s['flushes']}, replay==run {s['replay_matches_run']}/{n}")
        print(f"   full-span offline decodes that came back empty: {s['offline_full_empty']}")
        print(f"   mean WER vs ref: stream {s['mean_wer_stream']:.3f}, offline vad {s['mean_wer_offline_vad']:.3f}, offline unk "
              f"{s['mean_wer_offline_unk']:.3f}, offline lang {s['mean_wer_offline_lang']:.3f}")
        for r in s["worst"][: args.show]:
            print(f"-- {r['id']} lost={r['lost']} {[(l['mech'], ' '.join(l['words'])) for l in r['lost_runs']]}")
            print("   OFF:", r["offline"]); print("   STR:", r["stream"]); print("   REF:", r["reference"])
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=list))


if __name__ == "__main__":
    sys.exit(main())
