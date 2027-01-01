from collections import Counter, deque

import numpy as np

from core.components.telemetry.acoustic import AcousticTelemetryBus
from core.utils import clock, logging

log = logging.getLogger(__name__)

SHOWN_HINTS = ("move_closer", "audio_clipping")
CHUNK_BYTES = 6400
WINDOW_CHUNKS = 25
SHOW_AT_CHUNKS = 15
CLEAR_BELOW_CHUNKS = 5
FORGET_AFTER_SEC = 2.0
STAY_SEC = 10.0


class MicCoach:
    def __init__(self) -> None:
        self._failed = False
        self._heard_at = 0.0
        self._shown_at = 0.0
        self._given: set[str] = set()
        self._forget()

    def hear(self, pcm: bytes) -> str | None:
        if self._failed:
            return None
        try:
            return self._hear(pcm)
        except Exception:
            log.exception("Stopped microphone hints")
            self._failed = True
            return "" if self._shown else None

    def _forget(self) -> None:
        self._bus = AcousticTelemetryBus()
        self._pending = bytearray()
        self._recent: deque[str] = deque(maxlen=WINDOW_CHUNKS)
        self._shown = ""

    def _hear(self, pcm: bytes) -> str | None:
        now = clock.monotonic()
        before = self._shown
        if now - self._heard_at > FORGET_AFTER_SEC:
            self._forget()
        self._heard_at = now
        self._pending.extend(pcm)
        while len(self._pending) >= CHUNK_BYTES:
            samples = np.frombuffer(bytes(self._pending[:CHUNK_BYTES]), "<i2")
            del self._pending[:CHUNK_BYTES]
            self._recent.append(self._bus.observe(samples.astype(np.float32) / 32768).coach_hint)
            self._update(now)
        return self._shown if self._shown != before else None

    def _update(self, now: float) -> None:
        counts = Counter(hint for hint in self._recent if hint in SHOWN_HINTS)
        if self._shown:
            if counts[self._shown] < CLEAR_BELOW_CHUNKS and now - self._shown_at >= STAY_SEC:
                self._shown = ""
            return
        for hint, count in counts.items():
            if count >= SHOW_AT_CHUNKS and hint not in self._given:
                self._given.add(hint)
                self._shown, self._shown_at = hint, now
