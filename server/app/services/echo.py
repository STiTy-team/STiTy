import asyncio
import base64
import threading
import time
from collections import deque

import numpy as np

from core.components.echo.reference import EchoDecision, EchoDetector
from core.utils import logging
from core.utils.audio import SAMPLING_RATE, MultiChannelAudio, from_pcm_bytes

from app.models.audio import ConversationAudio
from app.models.conversation import ConversationEvent, SpeechChunk
from app.services.metrics import METRICS

log = logging.getLogger(__name__)

KEPT_SEC = 30.0
LEAD_SEC = 1.5
REMEMBERED_DROPS = 64
FOUND_BUT_KEPT = ("someone_else_speaks", "other_words")


class RoomEcho:
    def __init__(self, audio: ConversationAudio, before: "RoomEcho | None" = None) -> None:
        self._audio = audio
        self._lock = threading.Lock()
        self._dropped: deque[int] = deque(before._dropped if before else (), REMEMBERED_DROPS)
        self._broken = False
        self._detector = EchoDetector()
        self._sent: deque[tuple[SpeechChunk, float]] = deque()
        self._recent: deque[tuple[float, np.ndarray]] = deque()
        self._audible_until = float("-inf")
        self._previous_end = 0.0

    def note_sent(self, chunk: SpeechChunk) -> None:
        if self._broken:
            return
        now = self._audio.seconds
        seconds = len(chunk.audio) * 3 / 4 / 2 / chunk.sample_rate
        self._audible_until = max(now, self._audible_until) + seconds
        self._sent.append((chunk, now))

    def hear(self, chunk: MultiChannelAudio) -> None:
        if self._broken:
            return
        try:
            self._recent.append((chunk.start, np.mean(chunk.samples, axis=0)))
            while self._recent[0][0] < chunk.start - KEPT_SEC:
                self._recent.popleft()
        except Exception:
            self._turn_off()

    def end_lines(self, heard_to: float) -> None:
        self._previous_end = heard_to

    def is_dropped(self, event: ConversationEvent) -> bool:
        return event.segment.number in self._dropped

    async def drops(self, event: ConversationEvent) -> bool:
        decision = await self._judge(event, event.record.original)
        if decision is None:
            return False
        if decision.is_echo:
            self._dropped.append(event.segment.number)
            METRICS.inc("stity_echo_dropped_total")
            log.info(
                "Dropped a line that is our own speech (audio %.0f, covered %.2f, text %.2f)",
                decision.audio_match,
                decision.covered,
                decision.text_match,
            )
        elif decision.reason in FOUND_BUT_KEPT:
            METRICS.inc(f"stity_echo_kept_{decision.reason}_total")
        return decision.is_echo

    async def hears_us(self, event: ConversationEvent) -> bool:
        decision = await self._judge(event, event.record.text)
        return decision is not None and (decision.is_echo or decision.reason in FOUND_BUT_KEPT)

    async def _judge(self, event: ConversationEvent, text: str) -> EchoDecision | None:
        start = max(self._previous_end, event.started_at - LEAD_SEC)
        if self._broken or start > self._audible_until + self._detector.max_delay_sec:
            return None
        began = time.perf_counter()
        try:
            return await asyncio.to_thread(
                self._decide, list(self._recent), text, start, event.ended_at
            )
        except Exception:
            self._turn_off()
            return None
        finally:
            METRICS.observe_ms("echo_check", (time.perf_counter() - began) * 1000.0)

    def _decide(
        self,
        recent: list[tuple[float, np.ndarray]],
        text: str,
        start: float,
        end: float,
    ) -> EchoDecision:
        with self._lock:
            while self._sent:
                chunk, at_sec = self._sent.popleft()
                samples = from_pcm_bytes(base64.b64decode(chunk.audio))
                self._detector.note_spoken(chunk.text, samples, chunk.sample_rate, at_sec)
            start = max(start, recent[0][0]) if recent else start
            pieces = [np.zeros(0, dtype=np.float32)]
            for at, samples in recent:
                first = max(0, round((start - at) * SAMPLING_RATE))
                last = max(0, round((end - at) * SAMPLING_RATE))
                pieces.append(samples[first:last])
            return self._detector.is_echo(text, np.concatenate(pieces), start, end, SAMPLING_RATE)

    def _turn_off(self) -> None:
        if self._broken:
            return
        self._broken = True
        self._recent.clear()
        self._sent.clear()
        METRICS.inc("stity_echo_check_failed_total")
        log.exception("Stopped looking for our own speech in this room")
