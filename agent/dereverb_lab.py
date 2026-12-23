"""Linear dereverberation (WPE) ahead of the recognizer, turn by turn, transcriber only.
The filter is estimated on the turn plus the 6 s before it, as a live window would allow.
usage: uv run --project core/components/transcription/cohere python agent/dereverb_lab.py OUT.jsonl [--selftest]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "agent"), str(ROOT / "core/components/transcription/cohere")]
from front_lab_dsp import SR, read_wav  # noqa: E402

SIZE, SHIFT = 512, 128


def wpe(x, taps, delay=3, rounds=3):
    window = torch.hann_window(SIZE, dtype=torch.float64)
    y = torch.stft(torch.from_numpy(x.astype(np.float64)), SIZE, SHIFT, window=window, return_complex=True)
    bins, frames = y.shape
    past = torch.zeros(bins, taps, frames, dtype=y.dtype)
    for k in range(taps):
        lag = delay + k
        past[:, k, lag:] = y[:, : frames - lag]
    clean = y
    for _ in range(rounds):
        power = clean.abs() ** 2
        power = power.clamp_min(1e-6 * power.mean(1, keepdim=True) + 1e-12)
        weighted = past / power[:, None]
        cov = weighted @ past.mH
        cov = cov + 1e-6 * cov.diagonal(dim1=1, dim2=2).real.mean(1)[:, None, None] * torch.eye(taps)
        cross = weighted @ y.conj()[:, :, None]
        g = torch.linalg.solve(cov, cross)
        clean = y - (g.mH @ past)[:, 0]
    return torch.istft(clean, SIZE, SHIFT, window=window, length=len(x)).numpy().astype(np.float32)


def selftest():
    rng = np.random.default_rng(0)
    data = ROOT.parent / "datasets/northstar-chaos/audio/calm00.wav"
    dry = read_wav(data)[SR : 9 * SR]
    room = rng.standard_normal(SR // 2) * np.exp(-np.arange(SR // 2) / (0.08 * SR)) * 0.05
    room[0] = 1.0
    wet = np.convolve(dry, room)[: len(dry)].astype(np.float32)
    db = lambda e: 10 * np.log10(np.sum(dry ** 2) / np.sum(e ** 2))
    t = time.time()
    out = wpe(wet, 10)
    print(f"echo below speech: before {db(wet - dry):.1f} dB, after {db(out - dry):.1f} dB; {(time.time() - t) / 8:.3f} s per second of audio")


if "--selftest" in sys.argv:
    selftest()
    sys.exit()

import worker  # noqa: E402

DATA = ROOT.parent / "datasets/northstar-chaos"
OPEN = sorted(worker.LATIN_LANGUAGES | {"ar", "el", "ja", "ko", "zh"})
HOME = ["en", "ko"]
m = worker.CohereModel("CohereLabs/cohere-transcribe-2.0", None)
cache = {}
with open(sys.argv[1], "w") as f:
    for t in map(json.loads, open(DATA / "manifest.jsonl")):
        g = t["group"]
        if g not in cache:
            cache = {g: read_wav(DATA / f"audio/{g}.wav")}
        a, b = max(0, int((t["offset"] - 0.2) * SR)), int((t["offset"] + t["duration"] + 0.3) * SR)
        early = max(0, a - 6 * SR)
        x = cache[g][early:b]
        out = {}
        for name, taps, languages in (("raw", 0, OPEN), ("wpe5", 5, OPEN), ("wpe10", 10, OPEN), ("wpe20", 20, OPEN),
                                      ("home", 0, HOME), ("wpe10_home", 10, HOME)):
            y = (wpe(x, taps) if taps else x)[a - early:]
            words, _, lang = m.hypothesis_in(y, languages, [], False, 0.0, 2)
            s = m.word_scores if words else []
            n = sum(k for _, k in s)
            out[name] = [" ".join(w for w, _ in words), sum(v for v, _ in s) / n if n else None, lang]
        f.write(json.dumps({"id": t["id"], "context": 0, "out": out}, ensure_ascii=False) + "\n")
        f.flush()
