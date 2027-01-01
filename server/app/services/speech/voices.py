import uuid
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from core.components.registry import Partial, Transcribed
from core.utils import logging
from core.utils.audio import SAMPLING_RATE, MultiChannelAudio, to_pcm_bytes

from app.models.conversation import ConversationEvent

if TYPE_CHECKING:
    from app.services.speech.service import SpeechService

log = logging.getLogger(__name__)

KEPT_SEC = 12.0
REFERENCE_SEC = 6.0
SHORTEST_REFERENCE_SEC = 1.0
SHORTEST_OPEN_LINE_SEC = 1.5


class RoomVoices:
    def __init__(self, service: "SpeechService"):
        self._service = service
        self._room = uuid.uuid4().hex
        self._recent: deque[tuple[float, np.ndarray]] = deque()
        self._speakers: set[str] = set()
        self._closed = False

    def key(self, speaker: str) -> str:
        return f"{self._room}|{speaker}" if speaker in self._speakers else ""

    def hear(self, chunk: MultiChannelAudio) -> None:
        if self._closed:
            return
        try:
            self._recent.append((chunk.start, np.mean(chunk.samples, axis=0)))
            while self._recent[0][0] < chunk.start - KEPT_SEC:
                self._recent.popleft()
        except Exception:
            log.exception("Stopped matching voices to speakers")
            self.close()

    def learn(self, events: list[ConversationEvent]) -> None:
        if self._closed:
            return
        try:
            lines = [
                e for e in events
                if isinstance(e.record, Transcribed) and e.record.commit_reason not in ("overlap", "bargein")
            ]
            if lines:
                self._learn_from(lines)
            else:
                self._learn_from([e for e in events if self._is_newcomer(e)][-1:])
        except Exception:
            log.exception("Stopped matching voices to speakers")
            self.close()

    def _is_newcomer(self, event: ConversationEvent) -> bool:
        """Early translations are spoken before the line ends, so a new voice can't wait for it."""
        record = event.record
        return (
            isinstance(record, Partial)
            and bool(record.text and record.speaker)
            and record.speaker not in self._speakers
            and event.ended_at - event.started_at >= SHORTEST_OPEN_LINE_SEC
        )

    def _learn_from(self, lines: list[ConversationEvent]) -> None:
        speakers = {e.record.speaker for e in lines}
        if len(speakers) != 1 or "" in speakers:
            return
        audio = self._between(lines[0].started_at, lines[-1].ended_at)
        if len(audio) < SHORTEST_REFERENCE_SEC * SAMPLING_RATE:
            return
        speaker = speakers.pop()
        self._speakers.add(speaker)
        self._service.observe(self.key(speaker), to_pcm_bytes(audio))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._recent.clear()
        keys = [self.key(speaker) for speaker in self._speakers]
        self._speakers.clear()
        self._service.forget_voices(keys)

    def _between(self, start: float, end: float) -> np.ndarray:
        start = max(start, end - REFERENCE_SEC)
        pieces = []
        for at, samples in self._recent:
            first = max(0, round((start - at) * SAMPLING_RATE))
            last = max(0, round((end - at) * SAMPLING_RATE))
            pieces.append(samples[first:last])
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
