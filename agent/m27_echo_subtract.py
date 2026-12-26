"""M27: which human lines does the recognizer lose under our own speech, and does subtracting that speech first help?

Rebuilds the microphone of a finished m27_echo_live.py run (mode "on") from its result.json. CPU only.
  cohere/.venv/bin/python agent/m27_echo_subtract.py synth RUN     our speech again, clause by clause
  bench/.venv/bin/python  agent/m27_echo_subtract.py rebuild RUN   microphone signals, with and without subtraction
  cohere/.venv/bin/python agent/m27_echo_subtract.py asr RUN       one whole-line pass of the recognizer per signal
  bench/.venv/bin/python  agent/m27_echo_subtract.py score RUN
RUN is the --out directory of the live run. Signals: human (no echo), mic, whole (filter fitted on the whole
clip, an upper bound), causal (100 ms steps, delay unknown, only audio already heard).
"""
import json, os, sys, time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "server"), str(ROOT / "agent")]
SR, STEP, TAPS, BEFORE, NEEDED, FOUND = 16000, 1600, 1600, 80, 8000, 20.0
SIGNALS = ("human", "mic", "whole", "causal")


def synth(run):
    from core.components.tts.base import resample_audio, trim_silence
    from core.components.tts.clauses import split_clauses
    from core.components.tts.supertonic import SupertonicTts

    tts, out = SupertonicTts(num_threads=4), {}
    np.random.seed(0)
    for i, s in enumerate(json.load(open(run / "on/result.json"))["spoken"]):
        for j, clause in enumerate(split_clauses(s["text"])):
            r = tts.synthesize(clause.spoken, lang=s["language"], speed=1.15)
            out[f"{i}_{j}"] = resample_audio(trim_silence(r.audio, r.sample_rate, tail_sec=clause.tail_sec), r.sample_rate, SR)
    np.savez(run / "spoken.npz", **out)


def playback(result, spoken):
    asked = sorted(result["finals"] + result["early"], key=lambda f: f["at"])
    clips = []
    for i, s in enumerate(result["spoken"]):
        k = next(k for k, f in enumerate(asked) if f["translation"].strip() == s["text"].strip())
        sent, at = asked.pop(k)["at"], s.get("start")
        while at is not None and (name := f"{i}_{len(clips) and sum(c['utterance'] == i for c in clips)}") in spoken:
            clips.append(dict(utterance=i, sent=sent, at=at, x=spoken[name].astype(np.float64)))
            at += spoken[name].size / SR
    return clips


def line_starts(result, lines, clips):
    if "start" in result["human"][0]:
        return [(h["start"], h["end"]) for h in result["human"]]
    rng, now, out = np.random.default_rng(3), 0.0, []
    finals = [f["at"] for f in result["finals"]]
    events = finals + [f["at"] for f in result["early"]]
    waits = {}
    for c in clips:
        waits.setdefault(c["utterance"], [c["sent"], 0])[1] += 1
    for l, h in zip(lines, result["human"]):
        heard = max((c["at"] + c["x"].size / SR for c in clips if c["sent"] + 0.3 <= now), default=0.0)
        start = max(now + 0.3, heard + (-1.2 if h["over"] else rng.uniform(0.5, 2)))
        end, count = start + l["samples"].size / SR, sum(f <= now for f in finals)
        now += max(0, np.ceil((end - now) / 0.05)) * 0.05
        while now < end + 8 and (
            sum(f <= now for f in finals) == count
            or any(sent <= now < sent + 0.35 * n for sent, n in waits.values())
            or now - max((e for e in events if e <= now), default=0.0) < 0.5
        ):
            now += 0.05
        out.append((start, end))
    return out


def fitted(x, d, prior=None, strength=0.001):
    from scipy.linalg import solve_toeplitz

    size = 1 << int(2 * x.size).bit_length()
    X = np.fft.rfft(x, size)
    own = np.fft.irfft(np.abs(X) ** 2, size)[:TAPS]
    both = np.fft.irfft(np.fft.rfft(d, size) * np.conj(X), size)[:TAPS]
    weight = strength * own[0] + 1e-9
    own[0] += weight
    return solve_toeplitz(own, both if prior is None else both + weight * prior)


def subtract_whole(mic, clips):
    from scipy.signal import fftconvolve

    left = mic.copy()
    for c in clips:
        s, x = int(c["at"] * SR), np.pad(c["x"], (0, TAPS))
        left[s: s + x.size] -= fftconvolve(x, fitted(x, left[s: s + x.size]))[: x.size]
    return left


def subtract_causal(mic, clips):
    from scipy.signal import fftconvolve
    from core.components.echo.reference import place, to_rate

    left, spent, delays, known = mic.copy(), [], [], None
    clips = [dict(c, begins=None, echo=None) for c in clips]
    for s in range(0, mic.size - STEP + 1, STEP):
        now, began, busy = s + STEP, time.perf_counter(), False
        for c in clips:
            sent = int(c["sent"] * SR)
            if sent > now or now > sent + c["x"].size + 15 * SR:
                continue
            if c["begins"] is None:
                first = max(sent, now - 6 * SR)
                if now - first < NEEDED:
                    continue
                busy = True
                heard = to_rate(mic[first:now].astype(np.float32), SR)
                strength, at = place(heard, to_rate(c["x"].astype(np.float32), SR), 0, heard.size - NEEDED // 2)
                if strength < FOUND:
                    continue
                c["begins"] = first + 2 * at - BEFORE
                delays.append((now / SR - c["at"], first / SR + 2 * at / SR - c["at"]))
            b = c["begins"]
            if s - b > c["x"].size + TAPS:
                continue
            busy = True
            x, d = np.zeros(now - b), mic[b:now].copy()
            n = min(x.size, c["x"].size)
            x[:n] = c["x"][:n]
            for o in clips:
                if o is not c and o["echo"] is not None:
                    i, j = max(o["begins"], b), min(o["begins"] + o["echo"].size, now)
                    if j > i:
                        d[i - b: j - b] -= o["echo"][i - o["begins"]: j - o["begins"]]
            h = fitted(x, d, known, 0.02)
            c["echo"] = fftconvolve(x, h)[: x.size]
            left[s:now] -= c["echo"][-STEP:]
            if x.size >= max(SR, 0.9 * c["x"].size):
                known = h
        if busy:
            spent.append((time.perf_counter() - began) * 1e3)
    late = [d for d, _ in delays]
    print(f"clips found {len(delays)}/{len(clips)}, {np.median(late):.2f} s into the clip (median), misplaced {sum(abs(e) > 0.01 for _, e in delays)}")
    print(f"ms per 100 ms of audio: median {np.median(spent):.0f}, p90 {np.percentile(spent, 90):.0f}, max {max(spent):.0f}, load {os.getloadavg()[0]:.1f}")
    return left


def rebuild(run):
    import soundfile as sf
    from m21_echo_probe import DATA, ROOMS, in_room, loudness, loudspeaker
    from m27_echo_live import human_lines

    result = json.load(open(run / "on/result.json"))
    lines = human_lines()[: len(result["human"])]
    clips = playback(result, np.load(run / "spoken.npz"))
    times = line_starts(result, lines, clips)
    room = sf.read(DATA / f"augment/room/{ROOMS['test'][2]}.wav")[0]
    level = np.median([loudness(l["samples"]) for l in lines])
    size = int((times[-1][1] + 10) * SR)
    human, echo = np.zeros(size), np.zeros(size)
    for l, (start, _) in zip(lines, times):
        human[int(start * SR):][: l["samples"].size] += l["samples"]
    for c in clips:
        y = in_room(loudspeaker(c["x"], np.random.default_rng(5))[0], room, 10.0)
        part = echo[int(c["at"] * SR):][: y.size]
        part += (y * level / loudness(y))[: part.size]
    noise = 0.0006 * np.random.default_rng(27).standard_normal(size)
    mic = human + echo + noise
    signals = dict(human=human + noise, mic=mic, whole=subtract_whole(mic, clips), causal=subtract_causal(mic, clips))
    alone = (np.abs(echo) > 1e-3) & (np.abs(human) < 1e-4)
    print("echo alone, dB:", {k: round(10 * np.log10(np.mean(v[alone] ** 2)), 1) for k, v in signals.items() if k != "human"})
    np.savez(run / "signals.npz", times=np.array(times), **{k: v.astype(np.float32) for k, v in signals.items()})


def asr(run):
    import torch

    sys.path.insert(0, str(ROOT / "core/components/transcription/cohere"))
    from worker import CohereModel

    torch.set_num_threads(6)
    model, z = CohereModel("CohereLabs/cohere-transcribe-2.0", "cpu"), np.load(run / "signals.npz")
    with open(run / "recognized.jsonl", "w", buffering=1) as f:
        for i, (start, end) in enumerate(z["times"]):
            for k in SIGNALS:
                part = z[k][int(max(0, start - 0.3) * SR): int((end + 0.3) * SR)]
                words, _, _ = model.hypothesis_in(part, ["en", "ko"], [], False, 0.0, 2)
                f.write(json.dumps(dict(line=i, signal=k, text=" ".join(w for w, _ in words)), ensure_ascii=False) + "\n")


def score(run):
    from m27_echo_live import covered, human_lines

    lines, share = human_lines(), {k: [] for k in SIGNALS}
    for row in map(json.loads, open(run / "recognized.jsonl")):
        share[row["signal"]].append(covered(lines[row["line"]]["reference"]["transcript"], row["text"]))
    for k, v in share.items():
        print(f"{k:7} lost {sum(s < 0.5 for s in v)}/{len(v)}, mean share {np.mean(v):.3f}")


if __name__ == "__main__":
    dict(synth=synth, rebuild=rebuild, asr=asr, score=score)[sys.argv[1]](Path(sys.argv[2]))
