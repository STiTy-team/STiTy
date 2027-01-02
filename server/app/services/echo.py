import asyncio
import base64
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from core.components.echo.reference import EchoDecision, EchoDetector
from core.components.registry import Transcribed
from core.utils import logging
from core.utils.audio import SAMPLING_RATE, MultiChannelAudio, from_pcm_bytes

from app.models.audio import ConversationAudio
from app.models.conversation import ConversationEvent, SpeechChunk, SpeechHurried
from app.services.metrics import METRICS

log = logging.getLogger(__name__)

KEPT_SEC = 30.0
LEAD_SEC = 1.5
REMEMBERED_DROPS = 64
FOUND_BUT_KEPT = ("someone_else_speaks", "other_words")


@dataclass(frozen=True)
class EchoCheck:
    decision: EchoDecision
    mic_audio: np.ndarray
    ref_audios: list[np.ndarray]
    spoken_text: str


class RoomEcho:
    def __init__(
        self,
        audio: ConversationAudio,
        before: "RoomEcho | None" = None,
    ) -> None:
        self._audio = audio
        self._lock = threading.Lock()
        self._dropped: deque[int] = deque(before._dropped if before else (), REMEMBERED_DROPS)
        self._broken = False
        self._detector = EchoDetector()
        self._sent: deque[tuple[SpeechChunk, float, str]] = deque()
        self._hurried: deque[tuple[SpeechHurried, str]] = deque()
        self._sample_rate = 0
        self._recent: deque[tuple[float, np.ndarray]] = deque()
        self._audible_until = float("-inf")
        self._previous_end = 0.0

    @property
    def recovers_bargein(self) -> bool:
        return not self._broken

    def note_sent(self, chunk: SpeechChunk, listener: str = "") -> None:
        if self._broken:
            return
        now = self._audio.seconds
        self._audible_until = max(now, self._audible_until) + chunk.seconds
        self._sent.append((chunk, now, listener))

    def note_hurried(self, hurried: SpeechHurried, listener: str = "") -> None:
        if not self._broken:
            self._hurried.append((hurried, listener))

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

    def record_decision(self, event: ConversationEvent, decision: EchoDecision) -> bool:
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

    async def drops(self, event: ConversationEvent) -> bool:
        decision = await self._judge(event, event.record.original)
        if decision is None:
            return False
        return self.record_decision(event, decision)

    async def inspect(self, event: ConversationEvent) -> EchoCheck | None:
        start = max(self._previous_end, event.started_at - LEAD_SEC)
        if self._broken or start > self._audible_until + self._detector.max_delay_sec:
            return None
        began = time.perf_counter()
        try:
            return await asyncio.to_thread(
                self._decide_with_audio, list(self._recent), event.record.original, start, event.ended_at
            )
        except Exception:
            self._turn_off()
            return None
        finally:
            METRICS.observe_ms("echo_check", (time.perf_counter() - began) * 1000.0)

    def wants_bargein_recovery(self, check: EchoCheck, record: Transcribed) -> bool:
        if not check.ref_audios:
            return False
        if record.commit_reason in ("overlap", "bargein"):
            return False
        dec = check.decision
        if dec.is_echo:
            return True
        return dec.audio_match >= 20.0 and dec.covered >= 0.40 and (
            dec.text_match >= 0.25 or (record.confidence is not None and record.confidence < -0.20)
        )

    @property
    def audible_until(self) -> float:
        return self._audible_until

    async def hears_us(self, event: ConversationEvent) -> bool:
        decision = await self._judge(event, event.record.text)
        return decision is not None and (decision.is_echo or decision.reason in FOUND_BUT_KEPT)

    async def hears_us_recently(self, event: ConversationEvent, window_sec: float = 2.0) -> bool:
        decision = await self._judge(event, event.record.text, recent_sec=window_sec)
        return decision is not None and (decision.is_echo or decision.reason in FOUND_BUT_KEPT)

    async def _judge(
        self, event: ConversationEvent, text: str, *, recent_sec: float | None = None
    ) -> EchoDecision | None:
        start = max(self._previous_end, event.started_at - LEAD_SEC)
        if recent_sec is not None and recent_sec > 0.0:
            start = max(start, event.ended_at - recent_sec)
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

    def _slice_audio(
        self,
        recent: list[tuple[float, np.ndarray]],
        start: float,
        end: float,
    ) -> tuple[float, np.ndarray]:
        while self._sent:
            chunk, at_sec, listener = self._sent.popleft()
            samples = from_pcm_bytes(base64.b64decode(chunk.audio))
            self._sample_rate = chunk.sample_rate
            self._detector.note_spoken(
                chunk.text, samples, chunk.sample_rate, at_sec, key=(listener, chunk.utterance_id, chunk.seq)
            )
        while self._hurried and self._sample_rate:
            hurried, listener = self._hurried.popleft()
            self._detector.note_played_faster(
                (listener, hurried.utterance_id, hurried.seq),
                hurried.step / self._sample_rate,
                [start / self._sample_rate for start in hurried.starts],
                hurried.end / self._sample_rate,
            )
        start = max(start, recent[0][0]) if recent else start
        pieces = [np.zeros(0, dtype=np.float32)]
        for at, samples in recent:
            first = max(0, round((start - at) * SAMPLING_RATE))
            last = max(0, round((end - at) * SAMPLING_RATE))
            pieces.append(samples[first:last])
        return start, np.concatenate(pieces)

    def _decide(
        self,
        recent: list[tuple[float, np.ndarray]],
        text: str,
        start: float,
        end: float,
    ) -> EchoDecision:
        with self._lock:
            start, audio = self._slice_audio(recent, start, end)
            return self._detector.is_echo(text, audio, start, end, SAMPLING_RATE)

    def _decide_with_audio(
        self,
        recent: list[tuple[float, np.ndarray]],
        text: str,
        start: float,
        end: float,
    ) -> EchoCheck:
        with self._lock:
            start, audio = self._slice_audio(recent, start, end)
            decision = self._detector.is_echo(text, audio, start, end, SAMPLING_RATE)
            refs, spoken = self._detector.matching_references(start, end)
            return EchoCheck(decision, audio, refs, spoken)

    def _turn_off(self) -> None:
        if self._broken:
            return
        self._broken = True
        self._recent.clear()
        self._sent.clear()
        self._hurried.clear()
        METRICS.inc("stity_echo_check_failed_total")
        log.exception("Stopped looking for our own speech in this room")
