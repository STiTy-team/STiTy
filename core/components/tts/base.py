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
    try:
        import math
        from scipy.signal import resample_poly

        g = math.gcd(int(src_sr), int(dst_sr))
        return resample_poly(x, int(dst_sr) // g, int(src_sr) // g).astype(np.float32, copy=False)
    except Exception:
        n_out = max(1, int(round(x.size * dst_sr / src_sr)))
        old_pos = np.linspace(0.0, 1.0, x.size, dtype=np.float64)
        new_pos = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
        return np.interp(new_pos, old_pos, x).astype(np.float32, copy=False)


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
