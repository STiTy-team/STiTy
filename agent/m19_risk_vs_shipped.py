"""M19: does the M9 risk score beat the confirmation rules that already ship? CPU replay, dev traces only.

DECISION RULE (committed before any comparison number was computed)
  A sentence is WRONG when its words, ignoring case and punctuation, differ from what the recorded
  three-hearing decode finally confirmed. SAVED is seconds earlier than that decode, 0 when wrong.
  Primary arm: shipped rules OR risk score. The score is refitted on training recordings, on the sentence
  ends the shipped rules had not confirmed. Its limit is the one that saves most on the training
  recordings with no more wrong sentences there than the shipped rules alone.
  Second arm, same conditions: risk score instead of the shipped early rules.
  Test A: fit on northstar (4 scenes), test on YouTube v3 dev (4 videos).
  Test B: leave one recording out over all 8 recordings, pooled.
  WIRE IT only if one arm meets all of these in BOTH tests:
    1. the paired 95% interval of extra seconds saved per sentence over the shipped rules excludes 0,
       resampling recordings and resampling sentences;
    2. the mean extra saving is at least 0.1 s per sentence;
    3. it has no more wrong sentences than the shipped rules.
  Otherwise the score is dropped. False sentence ends (a full stop the final text does not have) and the
  best limit picked on the test data itself are reported but cannot turn a fail into a pass.

LIMIT: replay is exact only until a rule changes the forced prefix. After that the recorded decodes were made
with a shorter prefix than the live system would have used.

usage: bench/.venv/bin/python agent/m19_risk_vs_shipped.py --logs <main checkout>/agent/logs --out <json>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "core/components/transcription/cohere")]
import worker  # noqa: E402
from core.pipeline.divergence import _bare, _is_entity, _is_neg, _is_num, classify_divergence  # noqa: E402
from core.pipeline.risk_policy import DEFAULT_BIAS, DEFAULT_WEIGHTS, signals_from_raw  # noqa: E402

FEATS = ("inv_margin", "inv_confidence", "divergence", "edge_prox", "disagreement", "freshness")
SHIPPED = {"sure_end_margin": 1.5, "sure_mid_margin": 2.0, "eol_edge_sec": 0.3}
HUB = Path.home() / ".cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0/snapshots"
RNG_SEED = 19
N_BOOT = 10000

worker.trailing_silence = lambda silence: silence


@lru_cache(None)
def word_start_ids() -> frozenset:
    vocab = json.loads(next(HUB.glob("*/tokenizer.json")).read_text())["model"]["vocab"]
    items = vocab.items() if isinstance(vocab, dict) else ((t[0], i) for i, t in enumerate(vocab))
    return frozenset(i for t, i in items if t.startswith(worker.WORD_START))


class TraceModel:
    word_margins: list = []
    beam2_words: list = []

    def prompt(self, lang):
        return []

    def starts_word(self, token_id):
        return token_id in word_start_ids()


class TraceStream(worker.LocalAgreementStream):
    spans_now = None

    def __init__(self, **rules):
        super().__init__(TraceModel(), None, hop=0.5, poll=0.1, window=20.0, keep=6.0, agreement=3,
                         endpoint_silence=0.0, num_beams=2, early_speak=True, **rules)

    def _spans(self, alignment, units):
        if self.spans_now is None:
            return None
        return [(0.0, 0.0)] * (len(units) - len(self.spans_now)) + self.spans_now


def load(path: Path) -> list[dict]:
    """One dict per utterance: decodes with the whole hypothesis so far, and the final words with their times."""
    groups = defaultdict(list)
    for line in path.open():
        rec = json.loads(line)
        groups[rec["scene"], rec["utt"]].append(rec)
    out = []
    for (scene, utt), recs in groups.items():
        conf, conf_t, steps, gap_words, cut = [], [], [], 0, None
        for rec in recs:
            if rec.get("loop_restart"):
                steps.append({"restart": True})
                continue
            b1 = [(x["t"], x["ids"]) for x in rec["beam1"]]
            steps.append({
                "t": rec["t_scene"], "last": rec["last"], "n_conf": len(conf), "full": conf + b1, "b1": rec["beam1"],
                "beam2": rec["beam2"] or [], "beam_diff": rec["beam_diff"], "window_s": rec["window_s"],
                "sil": rec["sil"], "trimmed": cut is not None and rec["cut_s"] != cut, "agreed": rec["agreed_n"],
            })
            cut = rec["cut_s"]
            gap_words += len(rec["confirmed_added"]) - rec["agreed_n"]
            conf = conf + b1[: rec["agreed_n"]]
            conf_t += [rec["t_scene"]] * rec["agreed_n"]
        out.append({"scene": scene, "utt": utt, "steps": steps, "final": conf, "final_t": conf_t, "gap_words": gap_words})
    return out


def edits(a: list, b: list) -> list[int]:
    """Edit distance from all of a to every prefix of b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
    return row


def locate(done: list, full: list) -> int:
    """Where the words this rule already confirmed end inside a recorded hypothesis."""
    n = len(done)
    if len(full) >= n and all(a[1] == b[1] for a, b in zip(done, full)):
        return n
    base = max(0, n - 12)
    costs = edits([worker.bare(w) for w, _ in done[base:]], [worker.bare(w) for w, _ in full[base:n + 6]])
    return base + min(range(len(costs)), key=lambda p: (costs[p], abs(base + p - n)))


def features(step, words, meta, beam2, k, history, seen, base, t) -> dict:
    seg, texts = meta[: k + 1], [w for w, _ in words[: k + 1]]
    tokens = sum(x["n"] for x in seg)
    hearings = 0
    for h in reversed(history):
        if [w for w, _ in h[: k + 1]] != texts:
            break
        hearings += 1
    b2_same = len(beam2) > k and [worker.bare(w) for w in beam2[: k + 1]] == [worker.bare(w) for w in texts]
    whole = classify_divergence([w for w, _ in words], beam2, step["beam_diff"]).score
    end = seg[-1]["e"]
    sig = signals_from_raw(
        min_margin=min(x["min_m"] for x in seg), mean_logprob=sum(x["lp"] for x in seg) / max(1, tokens),
        divergence=whole if b2_same else max(whole, 0.45), edge_dist_sec=0.5 if end is None else step["window_s"] - end,
        agreement_count=max(1, hearings), word_age_sec=t - seen.get((base + k, worker.bare(texts[-1])), t),
    )
    return {"x": tuple(getattr(sig, f) for f in FEATS), "div": whole, "b2_diff": float(not b2_same),
            "digits": any(c.isdigit() for w in texts for c in w)}


def replay(utt: dict, rules: dict, extra=None, collect: list | None = None) -> dict:
    """Run the shipped worker's own rule methods over one recorded utterance."""
    stream = TraceStream(**rules)
    out, events, seen, ready = [], [], {}, []
    stats = {"steps": 0, "off_prefix": 0, "agree_mismatch": 0}
    final_bare = [worker.bare(w) for w, _ in utt["final"]]
    for step in utt["steps"]:
        if step.get("restart"):
            stream.history, stream.in_window = [], []
            continue
        if step["trimmed"]:
            stream.history = []
        t, full = step["t"], step["full"]
        done = [w for w, _ in out]
        pos = locate(done, full)
        stats["steps"] += 1
        stats["off_prefix"] += [w[1] for w in done] != [w[1] for w in full[:pos]]
        if pos < step["n_conf"]:
            for unit in full[pos: step["n_conf"]]:
                out.append((unit, t))
            stats["agree_mismatch"] += 1
            stream.history = [h[step["n_conf"] - pos:] for h in stream.history]
            pos = step["n_conf"]
        ahead = pos - step["n_conf"]
        words, meta, beam2 = full[pos:], step["b1"][ahead:], step["beam2"][ahead:]
        stream.model.word_margins = [x["min_m"] for x in meta]
        stream.model.beam2_words = beam2
        spans = [(x["s"], x["e"]) for x in meta]
        stream.spans_now = None if any(e is None for _, e in spans) else spans
        base = len(out)
        for i, (w, _) in enumerate(words):
            seen.setdefault((base + i, worker.bare(w)), t)
        n = len(words) if step["last"] else stream._agreed(words)
        kind = "flush" if step["last"] else "agree"
        if not step["last"]:
            for name, rule in (
                ("end", lambda: stream._surely_ended_by_margin(words) if stream.sure_end_margin is not None else 0),
                ("mid", lambda: stream._surely_mid_by_margin(words) if stream.sure_mid_margin is not None else 0),
                ("eol", lambda: stream._surely_eol_by_edge(words, True, step["window_s"])[0] if stream.eol_edge_sec > 0 else 0),
            ):
                m = rule()
                if m > n:
                    n, kind = m, name
            if collect is not None or extra is not None:
                for k in range(len(words) - 1, n - 1, -1):
                    if not worker.SENTENCE_END.search(words[k][0]):
                        continue
                    f = features(step, words, meta, beam2, k, stream.history, seen, base, t)
                    if collect is not None:
                        g = pos + k + 1
                        same = [worker.bare(w) for w, _ in full[pos:g]] == final_bare[pos:g]
                        collect.append({**f, "err": int(not same), "scene": utt["scene"], "utt": utt["utt"], "g": g,
                                        "t": t, "saved": utt["final_t"][g - 1] - t if g <= len(final_bare) else 0.0,
                                        "text": " ".join(w for w, _ in full[pos:g]),
                                        "final": " ".join(w for w, _ in utt["final"][pos:g])})
                    elif extra(f):
                        n, kind = k + 1, "extra"
                        break
            scores = [(x["lp"], x["n"]) for x in meta[:n]]
            n = worker.sure_of_script([w for w, _ in words[:n]], scores, out[-1][0][0] if out else "")
            for m in stream._ready_early_end(words, n, step["sil"])[:1]:
                if m > n:
                    ready.append((base + m, t, tuple(worker.bare(w) for w, _ in words[:m])))
        if n:
            events.append({"kind": kind, "t": t, "from": base, "to": base + n})
        out += [(unit, t) for unit in words[:n]]
        stream.final = [u for u, _ in out]
        stream.in_window = stream.in_window + words[:n]
        stream.partial = words[n:]
        stream.history = [h[n:] for h in stream.history if worker.common_prefix(h, words) >= n]
    return {"out": out, "events": events, "stats": stats, "ready": ready}


def sentences(utt: dict) -> list[tuple[int, int]]:
    spans, start = [], 0
    for i, (w, _) in enumerate(utt["final"]):
        if worker.SENTENCE_END.search(w):
            spans.append((start, i + 1))
            start = i + 1
    return spans


def risky(before: list[str], after: list[str]) -> list[str]:
    raws = before + after
    norms = [_bare(w) for w in raws]
    return [name for name, hit in (
        ("negation", any(_is_neg(n) for n in norms)),
        ("number", any(_is_num(r, n) for r, n in zip(raws, norms))),
        ("name", any(_is_entity(r) for r in raws)),
    ) if hit]


def score(utt: dict, run: dict, use_ready: bool = False) -> list[dict]:
    """Per final sentence: seconds saved against the three-hearing decode, whether its words changed, false ends."""
    got, fin = run["out"], utt["final"]
    a, b = [worker.bare(w) for (w, _), _ in got], [worker.bare(w) for w, _ in fin]
    where, changes = {}, []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            where.update({j1 + d: i1 + d for d in range(i2 - i1)})
        else:
            changes.append((i1, i2, j1, j2))
    rows = []
    for s, e in sentences(utt):
        hit = [c for c in changes if (c[2] < e and c[3] > s) or (c[2] == c[3] and s <= c[2] < e)]
        early = any(got[i][1] < utt["final_t"][min(j, len(fin) - 1)] for i1, i2, j, _ in hit for i in range(i1, i2))
        i = where.get(e - 1)
        t = got[i][1] if i is not None else utt["final_t"][e - 1]
        if use_ready and i is not None:
            seg = [worker.bare(w) for w, _ in fin[s:e]]
            for to, at, ws in run["ready"]:
                if to == i + 1 and at < t and list(ws) == seg[-len(ws):]:
                    t = at
        early_ends = sum(
            1 for j in range(s, e - 1)
            if j in where and worker.SENTENCE_END.search(got[where[j]][0][0]) and got[where[j]][1] < utt["final_t"][j])
        row = {"scene": utt["scene"], "utt": utt["utt"], "s": s, "wrong": int(bool(hit)), "early_wrong": int(early),
               "saved": 0.0 if hit else round(utt["final_t"][e - 1] - t, 3), "false_ends": early_ends}
        if hit:
            row["changed_words"] = sum(max(i2 - i1, j2 - j1) for i1, i2, j1, j2 in hit)
            row["diff"] = [(" ".join(w for (w, _), _ in got[i1:i2]), " ".join(w for w, _ in fin[j1:j2])) for i1, i2, j1, j2 in hit]
            row["risky"] = sorted({r for i1, i2, j1, j2 in hit for r in risky(
                [w for (w, _), _ in got[i1:i2]], [w for w, _ in fin[j1:j2]])})
            lo, hi = min(c[0] for c in hit), max(c[1] for c in hit)
            row["kinds"] = sorted({ev["kind"] for ev in run["events"] if ev["from"] < max(hi, lo + 1) and ev["to"] > lo})
            row["early_text"] = " ".join(w for (w, _), _ in got[max(0, lo - 6): hi + 4])
            row["final_text"] = " ".join(w for w, _ in fin[s:e])
        rows.append(row)
    return rows


def fit(rows: list[dict], cols, l2: float = 0.02, steps: int = 3000, lr: float = 0.5):
    x = np.array([cols(r) for r in rows], float)
    y = np.array([r["err"] for r in rows], float)
    w, b = np.full(x.shape[1], 0.2), -2.0
    for _ in range(steps):
        d = 1 / (1 + np.exp(-(x @ w + b))) - y
        w = np.maximum(0, w - lr * (x.T @ d / len(y) + l2 * w))
        b -= lr * d.mean()
    return w, b


def value(model, xs) -> float:
    return float(np.dot(model[0], xs) + model[1])


RISK = lambda r: r["x"]  # noqa: E731
CONF = lambda r: r["x"][1:2]  # noqa: E731


def run_arm(utts, rules, cols=None, model=None, limit=None, use_ready=False):
    extra = None if model is None else (lambda f: value(model, cols(f)) <= limit)
    rows = []
    for u in utts:
        rows += score(u, replay(u, rules, extra), use_ready)
    return rows


def candidates(utts, rules) -> list[dict]:
    rows = []
    for u in utts:
        replay(u, rules, collect=rows)
    return rows


def total(rows):
    return sum(r["wrong"] for r in rows), sum(r["saved"] for r in rows)


def sweep(utts, rules, cols, model, cands, n=60):
    vals = np.array(sorted(value(model, cols(c)) for c in cands))
    grid = sorted(set(np.quantile(vals, np.linspace(0, 0.98, n)).tolist()))
    return [(g, *total(run_arm(utts, rules, cols, model, g))) for g in grid]


def pick(curve, max_wrong, floor):
    ok = [c for c in curve if c[1] <= max_wrong and c[2] >= floor]
    return max(ok, key=lambda c: c[2])[0] if ok else -math.inf


def interval(diff_by_scene: dict[str, np.ndarray], how: str) -> list[float]:
    rng = np.random.default_rng(RNG_SEED)
    if how == "sentence":
        d = np.concatenate(list(diff_by_scene.values()))
        m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    else:
        s = np.array([v.sum() for v in diff_by_scene.values()])
        c = np.array([len(v) for v in diff_by_scene.values()])
        idx = rng.integers(0, len(s), (N_BOOT, len(s)))
        m = s[idx].sum(1) / c[idx].sum(1)
    return [round(float(q), 3) for q in np.quantile(m, (0.025, 0.975))]


def compare(arm, ref) -> dict:
    by = defaultdict(list)
    wr = defaultdict(list)
    for a, b in zip(arm, ref):
        assert (a["scene"], a["utt"], a["s"]) == (b["scene"], b["utt"], b["s"])
        by[a["scene"]].append(a["saved"] - b["saved"])
        wr[a["scene"]].append(a["wrong"] - b["wrong"])
    by = {k: np.array(v) for k, v in by.items()}
    wr = {k: np.array(v, float) for k, v in wr.items()}
    d = np.concatenate(list(by.values()))
    return {
        "extra_saved": round(float(d.mean()), 3), "ci_recording": interval(by, "recording"),
        "ci_sentence": interval(by, "sentence"), "extra_wrong": int(sum(v.sum() for v in wr.values())),
        "extra_wrong_rate_ci_recording": interval(wr, "recording"), "extra_wrong_rate_ci_sentence": interval(wr, "sentence"),
        "per_recording": {k: [round(float(v.mean()), 3), int(wr[k].sum()), len(v)] for k, v in by.items()},
    }


def summary(rows) -> dict:
    n = len(rows)
    bad = [r for r in rows if r["wrong"]]
    return {"sentences": n, "saved_per_sentence": round(sum(r["saved"] for r in rows) / n, 3), "wrong": len(bad),
            "wrong_rate": round(len(bad) / n, 4), "changed_words": sum(r["changed_words"] for r in bad),
            "number": sum("number" in r["risky"] for r in bad), "negation": sum("negation" in r["risky"] for r in bad),
            "name": sum("name" in r["risky"] for r in bad), "false_ends": sum(r["false_ends"] for r in rows)}


def live_words(run_dir: Path) -> dict[str, list[tuple[str, float]]]:
    """Every word a real server run confirmed, with the audio second it first appeared as confirmed."""
    items = defaultdict(lambda: {"lines": [], "words": []})
    for line in (run_dir / "events.jsonl").open():
        e = json.loads(line)
        if e["type"] not in ("partial", "transcribed"):
            continue
        it = items[e["item"]]
        if e["type"] == "transcribed":
            it["lines"] += e["original"].split()
            now = it["lines"]
        else:
            now = it["lines"] + e["confirmed"].split()
        it["words"] += [(w, e["audio"]) for w in now[len(it["words"]):]]
    return {k: v["words"] for k, v in items.items()}


def fidelity(utts, run_dir: Path) -> dict:
    live = live_words(run_dir)
    report = {}
    for name, rules in (("three hearings only", {}), ("shipped rules", SHIPPED)):
        mine = defaultdict(list)
        for u in utts:
            mine[u["scene"]] += [(w, t) for (w, _), t in replay(u, rules)["out"]]
        gaps, changed, n = [], 0, 0
        for scene, words in mine.items():
            a, b = [worker.bare(w) for w, _ in words], [worker.bare(w) for w, _ in live[scene]]
            n += len(b)
            for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
                if tag == "equal":
                    gaps += [live[scene][j1 + d][1] - words[i1 + d][1] for d in range(i2 - i1)]
                else:
                    changed += max(i2 - i1, j2 - j1)
        g = np.array(gaps)
        report[name] = {"live_words": n, "matched": len(g), "different_words": changed, "live_minus_replay_mean": round(float(g.mean()), 3),
                        "median": round(float(np.median(g)), 3), "within_0.3s": round(float((abs(g) <= 0.3).mean()), 3)}
    return report


def fold(train, test, tr_base, cols, or_shipped):
    """Fit and pick the limit on train; return the test rows at that limit and the whole test curve."""
    rules = SHIPPED if or_shipped else {}
    c = candidates(train, rules)
    model = fit(c, cols)
    max_wrong, base_saved = total(tr_base)
    curve = sweep(train, rules, cols, model, c)
    limit = pick(curve, max_wrong, base_saved if or_shipped else 0.0)
    test_curve = [(g, *total(run_arm(test, rules, cols, model, g))) for g, _, _ in curve]
    return {"model": model, "limit": limit, "rows": run_arm(test, rules, cols, model, limit), "test_curve": test_curve,
            "train_cands": len(c), "train_errors": sum(r["err"] for r in c)}


ARMS = {
    "shipped or risk": (RISK, True), "risk alone": (RISK, False),
    "confidence alone": (CONF, False), "shipped or confidence": (CONF, True),
}


def job(args):
    name, train, test, tr_base = args
    cols, or_shipped = ARMS[name]
    return fold(train, test, tr_base, cols, or_shipped)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ns, v3 = load(args.logs / "trace_ns_bf16.jsonl"), load(args.logs / "trace_v3_fp16.jsonl")
    both = ns + v3
    report = {}
    if args.runs:
        report["fidelity"] = {
            "northstar": fidelity(ns, args.runs / "1227-000926-RT-M15-CLOUD-V2"),
            "youtube v3 dev": fidelity(v3, args.runs / "1226-032045-EXP134-V3-vad800-fast"),
        }
        print(json.dumps(report["fidelity"], indent=1))
    by_scene = defaultdict(list)
    for u in both:
        by_scene[u["scene"]].append(u)
    base = {k: run_arm(us, SHIPPED) for k, us in by_scene.items()}
    rows_of = lambda us: [r for k in dict.fromkeys(u["scene"] for u in us) for r in base[k]]  # noqa: E731

    tests = {"A ns->v3": [(ns, v3)], "A' v3->ns": [(v3, ns)],
             "B leave one out": [([u for u in both if u["scene"] != k], by_scene[k]) for k in by_scene]}
    jobs = [(t, a, i, (a, tr, te, rows_of(tr))) for t, folds in tests.items() for a in ARMS for i, (tr, te) in enumerate(folds)]
    with ProcessPoolExecutor(20) as pool:
        done = dict(zip([j[:3] for j in jobs], pool.map(job, [j[3] for j in jobs])))
    for t, folds in tests.items():
        ref = [r for _, te in folds for r in rows_of(te)]
        early = [r for _, te in folds for r in run_arm(te, SHIPPED, use_ready=True)]
        block = {"three hearings": summary(run_arm([u for _, te in folds for u in te], {})), "shipped": summary(ref),
                 "shipped incl. early speak": summary(early)}
        for a in ARMS:
            parts = [done[t, a, i] for i in range(len(folds))]
            rows = [r for p in parts for r in p["rows"]]
            block[a] = {**summary(rows), "vs_shipped": compare(rows, ref),
                        "limits": [round(p["limit"], 3) for p in parts],
                        "wrong_lines": [{k: r[k] for k in ("scene", "kinds", "diff", "risky", "early_text", "final_text")} for r in rows if r["wrong"]]}
            if ARMS[a][1]:
                ready_rows = []
                for (tr, te), p in zip(folds, parts):
                    ready_rows += run_arm(te, SHIPPED, ARMS[a][0], p["model"], p["limit"], use_ready=True)
                block[a]["vs_shipped_incl_early_speak"] = compare(ready_rows, early)
            if len(folds) == 1:
                p, (w0, s0), n = parts[0], total(ref), len(ref)
                block[a]["weights"] = {"bias": round(float(p["model"][1]), 3), "w": [round(float(x), 3) for x in p["model"][0]]}
                block[a]["best_on_test_itself"] = {
                    f"+{k} wrong": round((max((s for _, w, s in p["test_curve"] if w <= w0 + k), default=0.0) - s0) / n, 3)
                    for k in (0, 1, 2, 5, 10, 20)}
        report[t] = block
        print("==", t)
        for a, v in block.items():
            print(f"  {a:26s}", {k: x for k, x in v.items() if k not in ("wrong_lines", "vs_shipped", "vs_shipped_incl_early_speak")})
            for k in ("vs_shipped", "vs_shipped_incl_early_speak"):
                if k in v:
                    print("      ", k, v[k])
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
