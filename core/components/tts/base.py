from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

import numpy as np

from .voice_profile import SpeakerAcousticProfile


@dataclass(frozen=True)
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    duration_sec: float
    voice_id: str
    rtf: float
    synth_ms: float


class TtsBackend(ABC):
    @abstractmethod
    def synthesize(
        self,
        text: str,
        *,
        lang: str = "en",
        speed: float = 1.0,
        profile: SpeakerAcousticProfile | None = None,
        speaker_id: str = "",
    ) -> SynthesisResult:
        raise NotImplementedError

    def close(self) -> None:
        return None


def _next_smooth(k: int) -> int:
    n = max(1, int(k))
    while True:
        r = n
        for p in (2, 3, 5, 7):
            while r % p == 0:
                r //= p
        if r == 1:
            return n
        n += 1


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0 or src_sr == dst_sr:
        return x
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError("Sample rates must be positive")
    n_out = max(1, int(round(x.size * dst_sr / src_sr)))
    g = math.gcd(src_sr, dst_sr)
    step_in, step_out = src_sr // g, dst_sr // g
    k = _next_smooth((x.size + step_in - 1) // step_in)
    pad_in, pad_out = k * step_in, k * step_out
    if pad_in > x.size:
        x_pad = np.zeros(pad_in, dtype=np.float32)
        x_pad[: x.size] = x
    else:
        x_pad = x
    spectrum = np.fft.rfft(x_pad)
    kept = np.zeros(pad_out // 2 + 1, dtype=spectrum.dtype)
    n = min(kept.size, spectrum.size)
    kept[:n] = spectrum[:n]
    out = np.fft.irfft(kept, pad_out)[:n_out] * (pad_out / pad_in)
    return out.astype(np.float32, copy=False)


def trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    *,
    tail_sec: float,
    lead_sec: float = 0.04,
    fade_ms: float = 20.0,
) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    frame = max(1, int(round(0.02 * sample_rate)))
    n_frames = (x.size + frame - 1) // frame
    padded_len = n_frames * frame
    if padded_len > x.size:
        buf = np.zeros(padded_len, dtype=np.float32)
        buf[: x.size] = x
    else:
        buf = x
    rms = np.sqrt(np.mean(buf.reshape(n_frames, frame) ** 2, axis=1))
    peak_rms = float(rms.max())
    if peak_rms <= 0.0:
        return x
    active = np.flatnonzero(rms > 0.01 * peak_rms)
    if active.size == 0:
        return x
    start = max(0, int(active[0]) * frame - int(lead_sec * sample_rate))
    speech_end = min(x.size, (int(active[-1]) + 1) * frame)
    end = speech_end + int(max(0.0, tail_sec) * sample_rate)
    out = x[start : min(end, x.size)].copy()
    if fade_ms > 0.0 and out.size > 1:
        fade_n = min(out.size, max(1, int(round(sample_rate * fade_ms / 1000.0))))
        if float(np.max(np.abs(out[-fade_n:]))) > 0.01 * peak_rms:
            t = np.linspace(0.0, np.pi * 0.5, fade_n, dtype=np.float32)
            out[-fade_n:] *= np.cos(t)
    if end > x.size:
        out = np.pad(out, (0, end - x.size))
    return out


def crossfade_stitch(
    chunks: list[np.ndarray],
    *,
    sample_rate: int = 22050,
    crossfade_ms: float = 15.0,
) -> np.ndarray:
    valid = [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks if c is not None and np.asarray(c).size > 0]
    if not valid:
        return np.zeros(0, dtype=np.float32)
    if len(valid) == 1:
        return valid[0]
    fade_n = max(0, int(round(sample_rate * crossfade_ms / 1000.0)))
    out = valid[0]
    for nxt in valid[1:]:
        n = min(fade_n, out.size, nxt.size)
        if n <= 1:
            out = np.concatenate([out, nxt])
            continue
        t = np.linspace(0.0, np.pi * 0.5, n, dtype=np.float32)
        fade_out = np.cos(t)
        fade_in = np.sin(t)
        overlap = out[-n:] * fade_out + nxt[:n] * fade_in
        out = np.concatenate([out[:-n], overlap, nxt[n:]])
    return out.astype(np.float32, copy=False)
