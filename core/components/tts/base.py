from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .voice_profile import SpeakerAcousticProfile


@dataclass(frozen=True)
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    duration_sec: float
    voice_id: str
    cloned: bool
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
        ref_audio: np.ndarray | None = None,
        ref_sr: int = 16000,
        speaker_id: str = "",
    ) -> SynthesisResult:
        raise NotImplementedError

    def close(self) -> None:
        return None


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0 or src_sr == dst_sr:
        return x
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError("Sample rates must be positive")
    n_out = max(1, int(round(x.size * dst_sr / src_sr)))
    spectrum = np.fft.rfft(x)[: n_out // 2 + 1]
    return (np.fft.irfft(spectrum, n_out) * (n_out / x.size)).astype(np.float32, copy=False)


def trim_silence(
    audio: np.ndarray, sample_rate: int, *, tail_sec: float, lead_sec: float = 0.04
) -> np.ndarray:
    level = np.abs(audio)
    if audio.size == 0 or not level.max():
        return audio
    loud = np.flatnonzero(level > 0.02 * level.max())
    start = max(0, int(loud[0]) - int(lead_sec * sample_rate))
    end = int(loud[-1]) + 1 + int(max(0.0, tail_sec) * sample_rate)
    return np.pad(audio[start:end], (0, max(0, end - audio.size)))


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
