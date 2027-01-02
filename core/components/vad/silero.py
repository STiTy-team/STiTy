from collections import deque

import numpy as np

from core.errors import ConfigError
from core.utils import audio as audio_mod
from core.utils import cache
from core.utils import logging

from .. import needs
from . import detectors
from .base import Detector, Heard, Speech

log = logging.getLogger(__name__)

SILERO_WINDOW_SAMPLES_AT_16K = 512
WINDOWS_KEPT = 4096
QUIETEST = 1e-10
LONG_TURN_START_SEC = 10.0
LONG_TURN_FULL_SEC = 20.0
MIN_ADAPTIVE_SILENCE_MS = 500


def adaptive_silence_ms(base_ms: int, open_sec: float) -> int:
    if base_ms <= MIN_ADAPTIVE_SILENCE_MS or open_sec <= LONG_TURN_START_SEC:
        return base_ms
    frac = min(1.0, (open_sec - LONG_TURN_START_SEC) / (LONG_TURN_FULL_SEC - LONG_TURN_START_SEC))
    return int(round(base_ms - frac * (base_ms - MIN_ADAPTIVE_SILENCE_MS)))


class _ProbTap:
    def __init__(self, model):
        self.model = model
        self.prob = 0.0

    def __call__(self, x, sampling_rate):
        out = self.model(x, sampling_rate)
        self.prob = out.item()
        return out

    def __getattr__(self, name):
        return getattr(self.model, name)


@detectors.register("silero")
class SileroVad(Detector):
    SETTINGS = {
        "min_silence_ms": ("min_silence_ms", int),
        "threshold": ("threshold", float),
        "speech_pad_ms": ("speech_pad_ms", int),
    }
    model_bytes = None

    @classmethod
    def needs(cls, settings: dict) -> list[needs.Missing]:
        return needs.package("silero_vad", "The silence detector")

    async def load(self) -> None:
        self.model_bytes = await cache.load("silero-vad", self._build_weights)
        log.info(
            "[LOAD] silero VAD min_silence=%dms threshold=%.2f",
            self.settings.get("min_silence_ms", 800),
            self.settings.get("threshold", 0.5),
        )

    async def _build_weights(self) -> bytes:
        import io

        import torch

        try:
            from silero_vad import load_silero_vad
        except ImportError as e:
            raise ConfigError(
                "vad 'silero' needs the silero-vad package (pip install silero-vad). "
                "Use `vad: none` to run without detection -- but say so in the "
                "config rather than letting a missing package decide the policy."
            ) from e

        buffer = io.BytesIO()
        torch.jit.save(load_silero_vad(), buffer)
        return buffer.getvalue()

    def start(self, **_) -> None:
        import io

        import torch
        from silero_vad import VADIterator

        super().start(**_)

        self.iterator = VADIterator(
            model=_ProbTap(torch.jit.load(io.BytesIO(self.model_bytes))),
            threshold=float(self.settings.get("threshold", 0.5)),
            sampling_rate=audio_mod.SAMPLING_RATE,
            min_silence_duration_ms=int(self.settings.get("min_silence_ms", 800)),
            speech_pad_ms=int(self.settings.get("speech_pad_ms", 160)),
        )
        self.buffer = np.empty(0, dtype=np.float32)
        self.disabled = False
        self.consumed = 0
        self.speech_started = 0.0
        self.turn_started = 0.0
        self.voiced_until = 0.0
        self.heard = deque(maxlen=WINDOWS_KEPT)

    def note_commit(self, at_sec: float) -> None:
        self.turn_started = max(getattr(self, "turn_started", 0.0), float(at_sec))

    def detect(self, audio: bytes) -> Speech | None:
        if self.disabled:
            return None
        import torch

        self.buffer = np.concatenate([self.buffer, audio_mod.from_pcm_bytes(audio)])
        ended = None
        try:
            offset = 0
            base_ms = int(self.settings.get("min_silence_ms", 800))
            while offset + SILERO_WINDOW_SAMPLES_AT_16K <= self.buffer.size:
                window = self.buffer[offset : offset + SILERO_WINDOW_SAMPLES_AT_16K]
                at = (
                    self.consumed + offset + SILERO_WINDOW_SAMPLES_AT_16K
                ) / audio_mod.SAMPLING_RATE
                open_since = max(self.speech_started, getattr(self, "turn_started", 0.0))
                eff_ms = (
                    adaptive_silence_ms(base_ms, max(0.0, at - open_since))
                    if getattr(self.iterator, "triggered", False)
                    else base_ms
                )
                if hasattr(self.iterator, "min_silence_samples"):
                    self.iterator.min_silence_samples = audio_mod.SAMPLING_RATE * eff_ms / 1000.0
                mark = self.iterator(torch.from_numpy(window), return_seconds=False)
                if mark is not None:
                    if "start" in mark:
                        self.speech_started = max(0.0, at)
                        self.turn_started = max(getattr(self, "turn_started", 0.0), self.speech_started)
                        self.spans.append([mark["start"] / audio_mod.SAMPLING_RATE, None])
                    if "end" in mark:
                        ended = Speech(
                            started_at=self.speech_started,
                            ended_at=max(0.0, at),
                            silence_waited_out_sec=eff_ms / 1000.0,
                        )
                        if hasattr(self.iterator, "min_silence_samples"):
                            self.iterator.min_silence_samples = (
                                audio_mod.SAMPLING_RATE * base_ms / 1000.0
                            )
                        if self.spans and self.spans[-1][1] is None:
                            self.spans[-1][1] = mark["end"] / audio_mod.SAMPLING_RATE
                voiced = self.iterator.model.prob >= self.iterator.threshold
                if voiced:
                    self.voiced_until = at
                level_db = 10 * float(np.log10(np.mean(window**2) + QUIETEST))
                self.heard.append(
                    Heard(at - SILERO_WINDOW_SAMPLES_AT_16K / audio_mod.SAMPLING_RATE, at, voiced, level_db)
                )
                offset += SILERO_WINDOW_SAMPLES_AT_16K
            self.consumed += offset
            self.buffer = self.buffer[offset:]
        except Exception as e:  # noqa: BLE001
            log.warning("[VAD-ERROR] disabled for this item: %s", e)
            self.disabled = True
            self.spans = []
            self.voiced_until = None
            self.heard = None
        return ended
