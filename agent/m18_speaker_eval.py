"""Line-level speaker accuracy of the online tracker. CPU only, $0, no ASR and no network.

usage (cohere venv, from the repo root):
  python agent/m18_speaker_eval.py replay           reproduce and score the labels of a saved run
  python agent/m18_speaker_eval.py compare          shipped tracker against alternatives on all data sets
  python agent/m18_speaker_eval.py causes           where the shipped labels go wrong
  python agent/m18_speaker_eval.py cost             CPU time of one embedding

Data: northstar dev scenes (real room, real ASR times), northstar-chaos dev conversations (real ASR times; guest
voices have no identity and are not scored), and conversations built from kosp2e single-speaker clips (zeroth and
covid, real speaker ids, invented timing drawn from the northstar lines).
"""
import difflib
import json
import os
import sys
import wave
from collections import Counter, defaultdict
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.components.transcription.cohere.speaker import CamPlusEmbedder, OnlineSpeakerTracker  # noqa: E402

SR = 16000
DATA = Path(os.environ.get("STITY_DATA_ROOT", Path.home() / "Desktop/projects/skkai/datasets"))
MAIN = Path.home() / "Desktop/projects/skkai/STiTy"
RUN = MAIN / "agent/runs/1227-000926-RT-M15-CLOUD-V2"
CHAOS_RUN = MAIN / "agent/runs/1226-110525-EXP140-SPK-CHAOS-fast"
CACHE = Path(os.environ.get("M18_CACHE", "/tmp/m18_cache"))
HELD_OUT = {"scene3", "scene4"}
CLEAR_SHARE = 0.8
KOSP2E = Path(os.environ.get("M18_KOSP2E", Path.home() / "archive/skkai/datasets/kosp2e/data"))


def load_float_wav(path):
    raw = Path(path).read_bytes()
    at = raw.index(b"data")
    assert raw[20:22] == b"\x03\x00" and int.from_bytes(raw[24:28], "little") == SR, path
    return np.frombuffer(raw[at + 8 : at + 8 + int.from_bytes(raw[at + 4 : at + 8], "little")], np.float32)


def load_wav(path):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def jsonl(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def letters(text):
    return [c for c in text.lower() if c.isalnum()]


class Embeddings:
    """CAM++ vectors keyed by (audio name, start sample, end sample), kept on disk."""

    def __init__(self, name):
        self.path = CACHE / f"{name}.npz"
        self.net = CamPlusEmbedder(num_threads=1)
        self.known = {}
        if self.path.is_file():
            with np.load(self.path) as z:
                self.known = {k: v for k, v in z.items()}
        self.fresh = 0

    def get(self, name, audio, a, b):
        a, b = max(0, int(a)), min(len(audio), int(b))
        key = f"{name}:{a}:{b}"
        if key not in self.known:
            v = self.net.embed(audio[a:b]) if b > a else None
            self.known[key] = np.zeros(0, np.float32) if v is None else v
            self.fresh += 1
        v = self.known[key]
        return v if v.size else None

    def save(self):
        if self.fresh:
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez(self.path, **self.known)
            self.fresh = 0


def reference_letters(rows, alignment):
    """Every reference letter with its time and speaker; another person's words inside a row keep their own speaker."""
    out = []
    for r in rows:
        text = letters(r["reference"]["transcript"])
        who, joined = [r["speaker"]] * len(text), "".join(text)
        for other in r["reference"].get("others", []):
            piece = "".join(letters(other["text"]))
            at = joined.find(piece)
            if at >= 0 and piece:
                who[at : at + len(piece)] = [other["speaker"]] * len(piece)
        spans = [(w["start"], w["end"]) for w in alignment.get(r["id"], []) for _ in letters(w["word"])]
        if len(spans) != len(text):
            unit = r["duration"] / max(len(text), 1)
            spans = [(unit * i, unit * (i + 1)) for i in range(len(text))]
        out += [(c, w, r["offset"] + a, r["offset"] + b) for c, w, (a, b) in zip(text, who, spans)]
    return out


def attach_truth(lines, ref):
    """Match recognised letters to reference letters; each line gets its speaker and the time it covers."""
    heard = [(c, i) for i, line in enumerate(lines) for c in letters(line["text"])]
    match = difflib.SequenceMatcher(None, [c for c, _ in heard], [r[0] for r in ref], autojunk=False)
    hits = defaultdict(list)
    for block in match.get_matching_blocks():
        for k in range(block.size):
            hits[heard[block.a + k][1]].append(ref[block.b + k])
    for i, line in enumerate(lines):
        got = [h for h in hits[i] if line["decided"] - 25 <= h[2] and h[3] <= line["decided"] + 0.3]
        if len(got) < max(2, 0.3 * len(letters(line["text"]))):
            line.update(truth="", share=0.0, start=None, end=None)
            continue
        votes = Counter(h[1] for h in got)
        line["truth"], top = votes.most_common(1)[0]
        line["share"] = top / len(got)
        line["start"], line["end"] = min(h[2] for h in got), max(h[3] for h in got)


def saved_conversations(run, dataset):
    rows = defaultdict(list)
    for r in jsonl(DATA / dataset / "manifest.jsonl"):
        if r["group"] not in HELD_OUT:
            rows[r["group"]].append(r)
    allowed = {r["id"] for g in rows.values() for r in g}
    aligned = DATA / dataset / "alignment.jsonl"
    alignment = {a["id"]: a["words"] for a in jsonl(aligned) if a["id"] in allowed} if aligned.is_file() else {}
    return conversations_of(run, DATA / dataset, rows, alignment)


def conversations_of(run, folder, rows, alignment):
    out = []
    for item in jsonl(run / "items.jsonl"):
        if item["id"] not in rows:
            continue
        lines, state, flushes, pending, committed = [], [], [], "", 0
        for r in item["records"]:
            if r["type"] == "speech":
                flushes.append((r["audio"], bool(pending)))
            elif r["type"] == "transcribed":
                lines.append({"text": r["original"], "decided": r["decision_audio_sec"], "was": r.get("speaker") or ""})
                committed += len(r["original"].split())
                state.append((r["decision_audio_sec"], committed))
            elif r["type"] == "partial":
                pending = r["pending"]
                state.append((r["audio"], committed + len(r["confirmed"].split())))
        group = sorted(rows[item["id"]], key=lambda r: r["offset"])
        conv = {"name": item["id"], "audio": load_wav(folder / group[0]["audio"]), "lines": lines}
        attach_truth(lines, reference_letters(group, alignment))
        conv["steps"] = decode_steps(conv, flushes, sorted(state))
        out.append(conv)
    return out


def chaos_conversations():
    """Calm and chaos versions of the acted scenes. Word times come from the clean recording, stretched to the new length."""
    source = {r["id"]: r for r in jsonl(DATA / "northstar-260928/manifest.jsonl") if r["group"] not in HELD_OUT}
    words = {a["id"]: a["words"] for a in jsonl(DATA / "northstar-260928/alignment.jsonl") if a["id"] in source}
    rows, alignment = defaultdict(list), {}
    for r in jsonl(DATA / "northstar-chaos/manifest.jsonl"):
        origin = source.get(r.get("origin", ""))
        if origin:
            ratio = r["duration"] / origin["duration"]
            alignment[r["id"]] = [{**w, "start": w["start"] * ratio, "end": w["end"] * ratio} for w in words.get(origin["id"], [])]
            r["reference"]["others"] = origin["reference"].get("others", [])
        if r["speaker"].startswith("guest"):
            r["speaker"] = "?"
        rows[r["group"]].append(r)
    named = {g for g, rs in rows.items() if all(r["speaker"] == "?" or r["speaker"].startswith("scene") for r in rs)}
    return conversations_of(CHAOS_RUN, DATA / "northstar-chaos", {g: rows[g] for g in named}, alignment)


def level(x, db=-26.0):
    return x * 10 ** (db / 20) / (np.sqrt(np.mean(x * x)) + 1e-9)


def trimmed(x, frame=320):
    x = level(x)
    loud = np.flatnonzero(np.sqrt(np.mean(x[: len(x) // frame * frame].reshape(-1, frame) ** 2, axis=1)) > 0.01)
    return x[loud[0] * frame : (loud[-1] + 1) * frame] if loud.size else x[:0]


def built_conversations(corpus, real, n_convs=12, n_lines=40, seed=0, room=False):
    """Conversations of 2-6 people from single-speaker clips. Line lengths, gaps and decision lags are drawn from the real scenes."""
    rng = np.random.default_rng([seed, len(corpus)])
    lengths, lags, gaps = [], [], []
    for conv in real:
        timed = [line for line in conv["lines"] if line["end"]]
        lengths += [max(0.5, line["end"] - line["start"]) for line in timed]
        lags += [min(3.0, max(0.3, line["decided"] - line["end"])) for line in timed]
        gaps += [min(3.0, max(0.0, b["start"] - a["end"])) for a, b in zip(timed, timed[1:]) if a["truth"] != b["truth"]]
    clips = defaultdict(list)
    for f in sorted((KOSP2E / corpus).glob("*.wav")):
        clips[f.stem.split("_")[0]].append(f)
    voices = sorted(v for v, fs in clips.items() if len(fs) >= 5)
    noise = load_wav(DATA / "augment/noise/cafe/demand_scafe_ch01.wav")
    rooms = sorted((DATA / "augment/room/restaurant").glob("*.wav"))
    out = []
    for n in range(n_convs):
        people = list(rng.choice(voices, 2 + n % 5, replace=False))
        parts, at, lines, who = [np.zeros(SR, np.float32)], 1.0, [], None
        left = {p: list(rng.permutation(len(clips[p]))) for p in people}
        while len(lines) < n_lines and any(left[p] for p in people if p != who):
            who = str(rng.choice([p for p in people if p != who and left[p]]))
            x, spot = trimmed(load_wav(clips[who][left[who].pop()])), 0
            for _ in range(int(rng.integers(1, 4))):
                size = int(rng.choice(lengths) * SR)
                piece = x[spot : spot + size]
                if len(piece) < 0.5 * SR:
                    break
                parts.append(piece)
                lines.append({"text": " ".join(["w"] * max(1, round(len(piece) / SR * 2.5))), "truth": who, "share": 1.0,
                              "start": at, "end": at + len(piece) / SR, "lag": float(rng.choice(lags))})
                at, spot = at + len(piece) / SR, spot + size
            pause = float(rng.choice(gaps))
            parts.append(np.zeros(int(pause * SR), np.float32))
            at = sum(map(len, parts)) / SR
        audio = np.concatenate([*parts, np.zeros(3 * SR, np.float32)])
        if room:
            echo = load_float_wav(rooms[n % len(rooms)])
            echo = echo[int(np.argmax(np.abs(echo))) :]
            size = len(audio) + len(echo)
            audio = level(np.fft.irfft(np.fft.rfft(audio, size) * np.fft.rfft(echo, size), size)[: len(audio)])
            start = int(rng.integers(0, max(1, len(noise) - len(audio))))
            audio = audio + level(np.resize(noise[start:], len(audio)), -26 - 12)
        conv = {"name": f"{corpus}{'-room' if room else ''}{n:02d}", "audio": audio.astype(np.float32), "lines": lines}
        out.append(built_timing(conv))
    return out


def built_timing(conv):
    state, flushes, said, last = [], [], 0, 0.0
    lines = conv["lines"]
    for i, line in enumerate(lines):
        n = len(line["text"].split())
        quiet = lines[i + 1]["start"] - line["end"] if i + 1 < len(lines) else 3.0
        closing = line["end"] + 0.8 if quiet >= 0.8 else None
        for k in range(n):
            spoken = line["start"] + (line["end"] - line["start"]) * (k + 1) / n
            last = max(last, min(spoken + line["lag"], closing or 1e9))
            state.append((last, said + k + 1))
        said += n
        line["decided"] = last
        if closing:
            flushes.append((round(closing, 2), last >= closing - 0.5))
    conv["steps"] = decode_steps(conv, flushes, state, chunk=0.1)
    return conv


def decode_steps(conv, flushes, state, hop=0.5, chunk=0.2):
    """Rebuild every decode: a grid of `hop` from each stream start, plus a closing decode when words were pending."""
    total = max(len(conv["audio"]) / SR, max((line["decided"] for line in conv["lines"]), default=0))
    starts = [0.0] + [t for t, _ in flushes]
    steps = []
    for i, start in enumerate(starts):
        stop, pending = flushes[i] if i < len(flushes) else (total, True)
        for k in range(1, int((stop - start) / hop + 1e-6) + 1):
            t = start + k * hop
            steps.append({"t": t, "start": start, "reply": float(np.ceil(round(t / chunk, 6)) * chunk)})
        if pending:
            steps.append({"t": stop, "start": start, "reply": stop})
    done = 0
    for s in steps:
        now = max([n for t, n in state if t <= s["reply"] + 1e-6], default=0)
        s["words"] = (done, max(now, done))
        done = max(now, done)
    return steps


def replay(conv, emb, tracker, tail=3.0):
    """The shipped path: every decode embeds the last `tail` seconds and assigns; a confirming decode assigns again and learns."""
    owner = [i for i, line in enumerate(conv["lines"]) for _ in line["text"].split()]
    votes, last = [Counter() for _ in conv["lines"]], [""] * len(conv["lines"])
    for s in conv["steps"]:
        a = max(s["start"], s["t"] - tail)
        vec = emb.get(conv["name"], conv["audio"], round(a * SR), round(s["t"] * SR))
        label = tracker.assign_vector(vec, learn=False)
        first, stop = s["words"]
        if stop > first:
            label = tracker.assign_vector(vec, learn=True) or label
        for w in range(first, min(stop, len(owner))):
            last[owner[w]] = label
            if label:
                votes[owner[w]][label] += 1
    return [v.most_common(1)[0][0] if v else last[i] for i, v in enumerate(votes)]


def one_to_one(pairs):
    """The naming label -> person that gets the most lines right, each person used once."""
    table = Counter(pairs)
    labels, people = sorted({p for p, _ in pairs}), sorted({t for _, t in pairs})

    @lru_cache(None)
    def best(i, used):
        if i == len(labels):
            return 0, ()
        top = best(i + 1, used)
        for j, person in enumerate(people):
            if not used >> j & 1 and table[labels[i], person]:
                n, rest = best(i + 1, used | 1 << j)
                top = max(top, (n + table[labels[i], person], ((labels[i], person), *rest)))
        return top

    return dict(best(0, 0)[1])


def score(lines, labels):
    use = [(lab, line) for lab, line in zip(labels, lines) if line["truth"] not in ("", "?") and line["share"] >= CLEAR_SHARE]
    named = [(lab, line["truth"]) for lab, line in use if lab]
    naming = one_to_one(named)
    right = sum(naming.get(lab) == who for lab, who in named)
    tp = fp = fn = 0
    for i in range(len(use)):
        for j in range(i):
            same = use[i][1]["truth"] == use[j][1]["truth"]
            joined = bool(use[i][0]) and use[i][0] == use[j][0]
            tp, fp, fn = tp + (same and joined), fp + (joined and not same), fn + (same and not joined)
    counts = Counter(lab for lab in labels if lab)
    return {
        "n": len(use), "right": right, "wrong": len(named) - right, "unknown": len(use) - len(named),
        "acc": right / max(len(use), 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "labels": len(counts), "people": len({line["truth"] for _, line in use}), "once": sum(c == 1 for c in counts.values()),
        "mixed": sum(bool(line["truth"]) and line["share"] < CLEAR_SHARE for line in lines),
        "waiter": sum(line["truth"] == "?" for line in lines), "unmatched": sum(not line["truth"] for line in lines),
    }


def show(title, rows):
    print(f"\n{title}\n{'scene':10} {'lines':>5} {'right':>5} {'wrong':>5} {'unk':>4} {'acc':>6} {'pairF1':>6} {'prec':>5} {'rec':>5} labels/people once")
    for name, m in rows:
        print(f"{name:10} {m['n']:5} {m['right']:5} {m['wrong']:5} {m['unknown']:4} {m['acc']:6.1%} {m['f1']:6.3f} "
              f"{m['precision']:5.2f} {m['recall']:5.2f} {m['labels']:6}/{m['people']} {m['once']:6}")
    n, r = sum(m["n"] for _, m in rows), sum(m["right"] for _, m in rows)
    print(f"{'pooled':10} {n:5} {r:5} {sum(m['wrong'] for _, m in rows):5} {sum(m['unknown'] for _, m in rows):4} "
          f"{r / max(n, 1):6.1%} {np.mean([m['f1'] for _, m in rows]):6.3f} (F1 is the mean of the scenes)")


def line_span(conv, i, shift=0.0):
    """The time a line covers: the aligned words, or everything since the previous line when it matched no reference."""
    line = conv["lines"][i]
    if line["start"] is not None:
        return line["start"] + shift, line["end"] + shift
    before = [x["end"] for x in conv["lines"][:i] if x["end"]]
    return max([*before[-1:], line["decided"] - 4.0]), line["decided"] - 0.5


def by_line(conv, emb, tracker, shift=0.0, pad=0.25):
    """One embedding per committed line, over that line's own audio, plus one over the 3 s that end with the line."""
    labels = []
    for i, line in enumerate(conv["lines"]):
        a, b = line_span(conv, i, shift)
        a, b = max(0.0, a - pad), min(b + pad, line["decided"] + max(shift, 0.0))
        own = emb.get(conv["name"], conv["audio"], round(a * SR), round(b * SR))
        wide = emb.get(conv["name"], conv["audio"], round(max(0.0, min(a, b - 3)) * SR), round(b * SR)) if tracker.wide_below else None
        labels.append(tracker.assign_line(own, wide, b - a - 2 * pad + 0.2))
    return labels


def by_decode(conv, emb, tracker, tail=3.0):
    """The shipped path, except that only a decode that confirms words may create a speaker."""
    owner = [i for i, line in enumerate(conv["lines"]) for _ in line["text"].split()]
    votes = [Counter() for _ in conv["lines"]]
    for s in conv["steps"]:
        first, stop = s["words"]
        if stop > first:
            a = max(s["start"], s["t"] - tail)
            label = tracker.assign_vector(emb.get(conv["name"], conv["audio"], round(a * SR), round(s["t"] * SR)), learn=True)
            for w in range(first, min(stop, len(owner))):
                votes[owner[w]][label] += bool(label)
    return [v.most_common(1)[0][0] if v else "" for v in votes]


class LineTracker:
    """Lab tracker. A voice near nobody starts a speaker; `alone` > 0 withholds the name until one line of that many
    seconds or two agreeing lines; `wide_below` > 0 lets a shorter unmatched line fall back to the 3 s before its end."""

    def __init__(self, threshold=0.38, alone=0.0, floor=0.2, wide_below=0.0, shortest=0.8, cap=8):
        self.threshold, self.alone, self.floor, self.wide_below = threshold, alone, floor, wide_below
        self.shortest, self.cap, self.voices, self.named = shortest, cap, [], 0

    def nearest(self, vec, named=False):
        near = [(float(v["sum"] @ vec / np.linalg.norm(v["sum"])), i) for i, v in enumerate(self.voices) if v["name"] or not named]
        sim, i = max(near, default=(-1.0, -1))
        return sim, self.voices[i] if near else None

    def shown(self, vec):
        sim, voice = self.nearest(vec, named=True)
        return voice["name"] if voice and sim >= self.floor else ""

    def assign_line(self, vec, wide, seconds):
        if vec is None:
            return ""
        sim, voice = self.nearest(vec)
        if sim >= self.threshold:
            if sim >= self.threshold + 0.05:
                voice["sum"] = voice["sum"] + vec
            voice["n"] += 1
        else:
            if voice and wide is not None and seconds < self.wide_below:
                near, other = self.nearest(wide, named=True)
                if near >= self.threshold:
                    return other["name"]
            if seconds < self.shortest or self.named >= self.cap:
                return self.shown(vec)
            voice = {"sum": vec.copy(), "n": 1, "name": ""}
            self.voices.append(voice)
        if not voice["name"] and (seconds >= self.alone or voice["n"] >= 2):
            self.named += 1
            voice["name"] = f"Speaker {self.named}"
        return voice["name"] or self.shown(vec)


SETS = ("northstar", "calm", "chaos", "zeroth", "zeroth-room", "covid", "covid-room")


@lru_cache(None)
def load_set(name):
    if name in ("calm", "chaos"):
        return [c for c in chaos_conversations() if c["name"].startswith(name)]
    real = saved_conversations(RUN, "northstar-260928")
    return real if name == "northstar" else built_conversations(name.split("-")[0], real, room=name.endswith("-room"))


SHIFTS = (-0.2, -0.1, 0.0, 0.1, 0.2)


def shipped(conv, emb, shift):
    steps = [{**s, "t": max(s["start"] + 0.1, s["t"] + shift)} for s in conv["steps"]]
    return replay({**conv, "steps": steps}, emb, OnlineSpeakerTracker(threshold=0.38))


WAYS = {
    "shipped": shipped,
    "only confirming decodes create": lambda c, e, d: by_decode(c, e, OnlineSpeakerTracker(threshold=0.38)),
    "line audio": lambda c, e, d: by_line(c, e, LineTracker(), d),
    "line audio, threshold .34": lambda c, e, d: by_line(c, e, LineTracker(0.34), d),
    "line audio, threshold .46": lambda c, e, d: by_line(c, e, LineTracker(0.46), d),
    "line audio, 2 s or two lines": lambda c, e, d: by_line(c, e, LineTracker(alone=2.0, floor=0.3), d),
    "line audio, 3 s fallback, .34": lambda c, e, d: by_line(c, e, LineTracker(0.34, floor=0.3, wide_below=1.6), d),
}


def run_set(name):
    emb, convs = Embeddings(name), load_set(name)
    out = {way: {c["name"]: [score(c["lines"], label(c, emb, d)) for d in SHIFTS] for c in convs} for way, label in WAYS.items()}
    emb.save()
    return out


def compare():
    with Pool(len(SETS)) as pool:
        found = dict(zip(SETS, pool.map(run_set, SETS)))
    for name, ways in found.items():
        gain = {way: {c: np.mean([m["right"] - m["wrong"] for m in ms]) for c, ms in convs.items()} for way, convs in ways.items()}
        n = sum(ms[0]["n"] for ms in ways["shipped"].values())
        print(f"\n{name}: {len(ways['shipped'])} conversations, {n} scored lines; means over {len(SHIFTS)} time shifts")
        for way, convs in ways.items():
            every = [m for ms in convs.values() for m in ms]
            total = {k: sum(m[k] for m in every) / len(SHIFTS) / n for k in ("right", "wrong", "unknown")}
            better = sum(gain[way][c] > gain["shipped"][c] for c in convs)
            worse = sum(gain[way][c] < gain["shipped"][c] for c in convs)
            print(f"  {way:32} right {total['right']:.1%} wrong {total['wrong']:.1%} blank {total['unknown']:.1%} "
                  f"pair F1 {np.mean([m['f1'] for m in every]):.3f} labels-people {np.mean([m['labels'] - m['people'] for m in every]):+.1f} "
                  f"used once {np.mean([m['once'] for m in every]):.1f} better/worse {better}/{worse}")
            if name in SETS[:3]:
                print("      right/wrong " + " ".join(f"{c}:{np.mean([m['right'] for m in ms]):.1f}/{np.mean([m['wrong'] for m in ms]):.1f}" for c, ms in convs.items()))


def causes():
    """Where the shipped labels go wrong, on the northstar dev scenes."""
    emb, groups, made = Embeddings("northstar"), defaultdict(lambda: [0, 0]), Counter()
    for c in load_set("northstar"):
        tracker, lines = OnlineSpeakerTracker(threshold=0.38), c["lines"]
        assign = tracker.assign_vector

        def watched(vec, learn=False, **kw):
            before = tracker.speaker_count
            label = assign(vec, learn=learn, **kw)
            made["confirming decode" if learn else "partial decode"] += tracker.speaker_count - before
            return label

        tracker.assign_vector = watched
        labels = replay(c, emb, tracker)
        made["shown to the user"] += len({lab for lab in labels if lab})
        naming = one_to_one([(lab, x["truth"]) for lab, x in zip(labels, lines) if lab and x["truth"] not in ("", "?")])
        for i, (lab, x) in enumerate(zip(labels, lines)):
            if x["truth"] in ("", "?") or x["share"] < CLEAR_SHARE:
                continue
            a, b = x["decided"] - 3.0, x["decided"]
            other = sum(max(0.0, min(b, y["end"]) - max(a, y["start"])) for y in lines if y["end"] and y["truth"] != x["truth"])
            size = x["end"] - x["start"]
            wrong = naming.get(lab) != x["truth"]
            for key in ("3 s window has over 1 s of someone else" if other > 1 else "3 s window has under 1 s of someone else",
                        "line under 1.2 s" if size < 1.2 else "line of 1.2 s or more"):
                groups[key][0] += wrong
                groups[key][1] += 1
    emb.save()
    for key, (wrong, n) in groups.items():
        print(f"{key:42} wrong {wrong}/{n} = {wrong / n:.0%}")
    print("speakers created by:", dict(made))


def cost():
    import time

    net, audio = CamPlusEmbedder(), load_set("northstar")[0]["audio"]
    net.embed(audio[10 * SR : 13 * SR])
    for sec in (1, 2, 3):
        took = []
        for k in range(40):
            a, began = (12 + k) * SR, time.perf_counter()
            net.embed(audio[a : a + sec * SR])
            took.append(1000 * (time.perf_counter() - began))
        print(f"{sec} s of audio: median {np.median(took):.1f} ms, p95 {np.percentile(took, 95):.1f} ms")
    convs = load_set("northstar")
    print(f"shipped: {sum(len(c['steps']) for c in convs) / sum(len(c['lines']) for c in convs):.1f} embeddings per committed line")


def main():
    emb = Embeddings("northstar")
    was, now = [], []
    for c in saved_conversations(RUN, "northstar-260928"):
        got, old = replay(c, emb, OnlineSpeakerTracker(threshold=0.38)), [line["was"] for line in c["lines"]]
        print(c["name"], f"replayed label equals the saved one on {sum(a == b for a, b in zip(got, old))}/{len(old)} lines;",
              "differ:", [(line["text"][:18], a, b) for line, a, b in zip(c["lines"], old, got) if a != b][:8])
        was.append((c["name"], score(c["lines"], old)))
        now.append((c["name"], score(c["lines"], got)))
    emb.save()
    show("saved labels", was)
    show("replayed labels", now)
    print({n: (m["mixed"], m["waiter"], m["unmatched"]) for n, m in was}, "(mixed, waiter, unmatched)")


if __name__ == "__main__":
    {"replay": main, "compare": compare, "causes": causes, "cost": cost}[sys.argv[1] if len(sys.argv) > 1 else "replay"]()
