import wave

import numpy as np

SR = 16000
STEP = SR // 50


def read_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def level(x, clean, max_gain_db=15.0, range_db=30.0, width_sec=0.6):
    n = len(x) // STEP
    if n < 5:
        return x
    power = np.mean(clean[:n * STEP].reshape(n, STEP) ** 2, 1)
    width = int(width_sec * SR / STEP) | 1
    kernel = np.hanning(width + 2)[1:-1]
    kernel /= kernel.sum()
    db = 10 * np.log10(np.convolve(power, kernel, "same") + 1e-10)
    loud = np.percentile(db, 95)
    speech = db > max(loud - range_db, -65)
    gain = np.where(speech, np.clip(loud - 3 - db, 0, max_gain_db), 0.0)
    gain = np.convolve(gain, kernel, "same")
    curve = np.interp(np.arange(len(x)), (np.arange(n) + 0.5) * STEP, gain)
    y = x * 10 ** (curve / 20)
    return (y / max(1.0, np.abs(y).max() / 0.97)).astype(np.float32)
