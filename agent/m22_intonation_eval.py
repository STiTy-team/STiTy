"""Score rising-pitch question detection on real Korean sentence ends, then replay it on the lines production ended with a period."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "agent")]

import librosa
import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.components.prosody.intonation import SR, detect_rising_intonation, is_ambiguous_korean_ending
from m22_question_marks import DATA, DEV, HANGUL, MAIN, RUNS, align, chars_with_marks, lines_of

HOP = 160
LOOKBACK_SEC = 3.0


@lru_cache(maxsize=4)
def audio_of(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    assert sr == SR, (path, sr)
    return x


def manifest_of(dataset: str) -> list[dict]:
    rows = [json.loads(l) for l in (DATA / dataset / "manifest.jsonl").open()]
    return [r for r in rows if dataset not in DEV or r["group"] in DEV[dataset]]


def aligned_char_ends(dataset: str) -> dict[str, list[float]]:
    allowed_ids = {r["id"] for r in manifest_of(dataset)}
    out = {}
    for line in (DATA / dataset / "alignment.jsonl").open():
        row = json.loads(line)
        if row["id"] in allowed_ids:
            out[row["id"]] = [w["end"] for w in row["words"] for ch in w["word"] if ch.isalnum()]
    return out


def reference_ends() -> tuple[list[dict], dict]:
    clips, dropped = [], {"alignment length mismatch": 0}
    for dataset in DEV:
        ends = aligned_char_ends(dataset)
        for row in manifest_of(dataset):
            if row["src_lang"] != "ko":
                continue
            text = row["reference"]["transcript"]
            chars, marks, positions = chars_with_marks(text)
            times = ends[row["id"]]
            if len(times) != len(chars):
                dropped["alignment length mismatch"] += 1
                continue
            for i, ch in enumerate(chars):
                last = i == len(chars) - 1
                if not HANGUL.match(ch) or not (marks[i] in ("?", ".") or (last and not marks[i])):
                    continue
                tail = text[: positions[i] + 1]
                clips.append({"set": dataset, "rec": row["group"], "speaker": row["speaker"], "question": marks[i] == "?",
                              "marked": bool(marks[i]), "ambiguous": is_ambiguous_korean_ending(tail), "text": tail[-30:],
                              "path": str(DATA / dataset / row["audio"]), "end": row["offset"] + times[i],
                              "start": row["offset"]})
    for row in manifest_of("hike-longform"):
        text = row["reference"]["transcript"].strip()
        chars, marks, _ = chars_with_marks(text)
        if not HANGUL.match(chars[-1]) or marks[-1] not in ("?", "."):
            continue
        path = str(DATA / "hike-longform/audio" / f"{row['group']}.wav")
        clips.append({"set": "hike", "rec": row["group"], "speaker": "", "question": marks[-1] == "?", "marked": True,
                      "ambiguous": is_ambiguous_korean_ending(text.rstrip("?. ")), "text": text[-30:], "path": path,
                      "end": row["offset"] + row["duration"], "start": row["offset"]})
    return clips, dropped


def same_words_nearby(ref: list[str], i: int | None, words: list[str]) -> int | None:
    """Overlapped speakers can be transcribed in another order; prefer the nearest reference spot with the same last four characters."""
    if i is None:
        return None
    spots = [k for k in range(max(3, i - 20), min(len(ref), i + 21)) if ref[k - 3 : k + 1] == words]
    return min(spots, key=lambda k: abs(k - i), default=i)


def production_ends() -> tuple[list[dict], dict]:
    clips, counts = [], {"our Korean . or open line ends": 0, "without a reference time": 0}
    for name in ("ns cloud", "v3 cloud"):
        dataset = "northstar-260928" if name.startswith("ns") else "northstar-v3"
        ends = aligned_char_ends(dataset)
        for line in (MAIN / "agent/runs" / RUNS[name] / "items.jsonl").open():
            item = json.loads(line)
            turns = sorted((r for r in manifest_of(dataset) if r["group"] == item["id"]), key=lambda r: r["offset"])
            r_chars, r_marks, r_time, r_start = [], [], [], []
            for row in turns:
                c, k, _ = chars_with_marks(row["reference"]["transcript"])
                times = ends[row["id"]]
                times = times if len(times) == len(c) else [None] * len(c)
                r_chars, r_marks = r_chars + c, r_marks + k
                r_time += [None if t is None else row["offset"] + t for t in times]
                r_start += [row["offset"]] * len(c)
            h_chars, h_marks, h_at = [], [], []
            lines = lines_of(item)
            for n, rec in enumerate(lines):
                c, k, p = chars_with_marks(rec["original"])
                h_chars, h_marks = h_chars + c, h_marks + k
                h_at += [(n, q, i == len(c) - 1) for i, q in enumerate(p)]
            inverse = {int(j): i for i, j in enumerate(align(r_chars, h_chars)) if j >= 0}
            for j, ch in enumerate(h_chars):
                n, pos, last = h_at[j]
                if not HANGUL.match(ch) or h_marks[j] == "?" or not (h_marks[j] == "." or last):
                    continue
                text = lines[n]["original"][: pos + 1]
                counts["our Korean . or open line ends"] += 1
                i = same_words_nearby(r_chars, inverse.get(j), h_chars[max(0, j - 3) : j + 1])
                if i is None or r_time[i] is None:
                    counts["without a reference time"] += 1
                    continue
                clips.append({"set": dataset, "rec": item["id"], "question": r_marks[i] == "?",
                              "marked": True, "ambiguous": is_ambiguous_korean_ending(text), "text": text[-40:], "translation": lines[n].get("translation", ""),
                              "path": str(DATA / dataset / turns[0]["audio"]), "end": r_time[i], "start": r_start[i]})
    return clips, counts


def rise(times: np.ndarray, st: np.ndarray) -> tuple[float, float]:
    if len(st) < 3:
        return np.nan, np.nan
    third = max(1, len(st) // 3)
    return float(np.median(st[-third:]) - np.median(st[:third])), float(np.polyfit(times, st, 1)[0])


def measure(clip: dict) -> dict:
    x = audio_of(clip["path"])
    end = min(len(x), int(clip["end"] * SR))
    if clip["set"] == "hike":
        seg = x[max(0, int(clip["start"] * SR)) : end]
        level = np.sqrt(np.convolve(seg**2, np.ones(320) / 320, "same"))
        loud = np.nonzero(level > 0.1 * np.percentile(level, 95))[0]
        end = int(clip["start"] * SR) + int(loud[-1]) + 1
    out = {}
    for tail in (300, 500, 800):
        begin = max(0, end - int(LOOKBACK_SEC * SR))
        r = detect_rising_intonation(x[begin:end], tail_ms=tail)
        voiced = r.voiced_frames >= 3
        out[f"shipped tracker, slope, {tail} ms"] = r.slope_st_per_sec if voiced else np.nan
        out[f"shipped tracker, rise, {tail} ms"] = r.rise_st if voiced else np.nan
        if tail == 300:
            out["fires"] = r.rising
    begin = max(0, end - int(LOOKBACK_SEC * SR), int(clip["start"] * SR) if clip["set"] == "hike" else 0)
    f0, voiced, _ = librosa.pyin(x[begin:end], fmin=65, fmax=450, sr=SR, frame_length=1024, hop_length=HOP)
    t = np.arange(len(f0)) * HOP / SR
    keep = voiced & np.isfinite(f0)
    t, st = t[keep], 12 * np.log2(f0[keep] / 100)
    stop = (end - begin) / SR
    for tail in (300, 500, 800):
        m = t >= stop - tail / 1000
        out[f"pYIN, rise, {tail} ms"], out[f"pYIN, slope, {tail} ms"] = rise(t[m], st[m])
    near = st[t >= stop - 0.3]
    out["last_level"] = float(np.median(near[-8:])) if len(near) >= 3 else np.nan
    out["pYIN, final pitch above the line's median"] = out["last_level"] - float(np.median(st)) if len(st) else np.nan
    spread = float(np.percentile(st, 75) - np.percentile(st, 25)) if len(st) > 10 else np.nan
    out["pYIN, same divided by the line's pitch spread"] = out["pYIN, final pitch above the line's median"] / max(spread, 1.0)
    out["line_median"] = float(np.median(st)) if len(st) else np.nan
    return out


SCORES = ["shipped tracker, slope, 300 ms", "shipped tracker, rise, 300 ms", "shipped tracker, slope, 500 ms", "shipped tracker, rise, 500 ms",
          "shipped tracker, rise, 800 ms", "pYIN, slope, 300 ms", "pYIN, rise, 300 ms", "pYIN, rise, 500 ms", "pYIN, rise, 800 ms",
          "pYIN, final pitch above the line's median", "pYIN, same divided by the line's pitch spread",
          "pYIN, final pitch above the speaker's median"]


def add_speaker_level(clips: list[dict], reference: list[dict]) -> None:
    medians = {}
    for c in reference:
        medians.setdefault(c["rec"], []).append(c["line_median"])
    for c in clips:
        c["pYIN, final pitch above the speaker's median"] = c["last_level"] - np.nanmedian(medians[c["rec"]])


def scores_of(clips: list[dict], name: str) -> np.ndarray:
    v = np.array([c[name] for c in clips], dtype=float)
    return np.where(np.isfinite(v), v, -99.0)


def auroc_ci(y: np.ndarray, s: np.ndarray, seed: int = 0) -> str:
    if y.sum() < 2 or (~y).sum() < 2:
        return "n/a"
    rng, boot = np.random.default_rng(seed), []
    pos, neg = np.nonzero(y)[0], np.nonzero(~y)[0]
    for _ in range(1000):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        boot.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"{roc_auc_score(y, s):.2f} [{lo:.2f}, {hi:.2f}]"


def wilson(k: int, n: int) -> str:
    if not n:
        return "0/0"
    z, p = 1.96, k / n
    mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return f"{k}/{n} = {p:.0%} [{max(0, mid - half):.0%}, {min(1, mid + half):.0%}]"


def threshold_for(y: np.ndarray, s: np.ndarray, false_alarm: float) -> float:
    return float(np.quantile(s[~y], 1 - false_alarm)) + 1e-6


def matrix(clips: list[dict]) -> np.ndarray:
    return np.stack([np.clip(scores_of(clips, n), -12, 12) if "slope" not in n else np.clip(scores_of(clips, n), -60, 60) for n in SCORES], 1)


def replay(title: str, production: list[dict], reference: list[dict]) -> None:
    y = np.array([c["question"] for c in production])
    print(f"\n## lines production ended without '?', {title}: {len(production)} ends, {y.sum()} are questions in the reference")
    for c in production:
        if c["question"]:
            print(f"  Q {c['rec']} {c['end']:.1f}s | {c['text']} | mt: {c['translation'][:90]} | fires {c['fires']}, slope {c[SCORES[0]]:.1f}, above median {c[SCORES[9]]:.1f}")
    def report(label: str, hit: np.ndarray) -> None:
        print(f"  {label}: turns {int((hit & y).sum())} questions right, breaks {int((hit & ~y).sum())} statements")
    report("shipped thresholds", np.array([c["fires"] for c in production]))
    names = [SCORES[0], SCORES[1], SCORES[7], SCORES[9], SCORES[10], SCORES[11]]
    for fa in (0.10, 0.05, 0.02):
        for name in names + ["all features, logistic regression"]:
            hit = np.zeros(len(production), bool)
            for rec in {c["rec"] for c in production}:
                train = [c for c in reference if c["rec"] != rec]
                ty = np.array([c["question"] for c in train])
                idx = [i for i, c in enumerate(production) if c["rec"] == rec]
                test = [production[i] for i in idx]
                if name in SCORES:
                    ts, s = scores_of(train, name), scores_of(test, name)
                else:
                    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)).fit(matrix(train), ty)
                    ts, s = model.decision_function(matrix(train)), model.decision_function(matrix(test))
                hit[idx] = s >= threshold_for(ty, ts, fa)
            report(f"{name}, threshold at {fa:.0%} false alarms on other recordings", hit)
    print("  best threshold picked on these very lines (upper bound, not usable):")
    for name in names:
        s = scores_of(production, name)
        best = max(((int((y & (s >= t)).sum()), -int((~y & (s >= t)).sum())) for t in np.unique(s) if 3 * (~y & (s >= t)).sum() <= (y & (s >= t)).sum()), default=(0, 0))
        print(f"    {name}: {best[0]} right, {-best[1]} broken")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reference, dropped = reference_ends()
    production, production_counts = production_ends()
    with ProcessPoolExecutor(8) as pool:
        for group in (reference, production):
            for clip, feats in zip(group, pool.map(measure, group, chunksize=8)):
                clip.update(feats)
    add_speaker_level(reference, reference)
    add_speaker_level(production, reference)
    print("dropped:", dropped, "| production:", production_counts)

    views = {"all": reference, "ambiguous endings only": [c for c in reference if c["ambiguous"]],
             "ambiguous, northstar + v3 (real conversation)": [c for c in reference if c["ambiguous"] and c["set"] != "hike"],
             "ambiguous, hike": [c for c in reference if c["ambiguous"] and c["set"] == "hike"]}
    for title, clips in views.items():
        y = np.array([c["question"] for c in clips])
        print(f"\n## {title}: {y.sum()} questions, {(~y).sum()} statements")
        fires = np.array([c["fires"] for c in clips])
        print(f"  shipped rule: precision {wilson(int((fires & y).sum()), int(fires.sum()))}, recall {wilson(int((fires & y).sum()), int(y.sum()))}, false alarms {wilson(int((fires & ~y).sum()), int((~y).sum()))}")
        for name in SCORES:
            print(f"  AUROC {auroc_ci(y, scores_of(clips, name))}  {name}")

    print("\n## by recording, ambiguous endings")
    amb = views["ambiguous endings only"]
    for rec in dict.fromkeys(c["rec"] for c in amb):
        clips = [c for c in amb if c["rec"] == rec]
        y = np.array([c["question"] for c in clips])
        fires = np.array([c["fires"] for c in clips])
        print(f"  {rec}: {y.sum()} Q / {(~y).sum()} S | shipped fires on {int((fires & y).sum())} Q, {int((fires & ~y).sum())} S | slope {auroc_ci(y, scores_of(clips, SCORES[0]))} | above line median {auroc_ci(y, scores_of(clips, SCORES[9]))}")

    replay("endings the module calls ambiguous", [c for c in production if c["ambiguous"]], amb)
    replay("any ending", production, reference)
    args.out.write_text(json.dumps({"reference": reference, "production": production}, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
