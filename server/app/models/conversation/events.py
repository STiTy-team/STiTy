from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Self

from core.components.registry import Folded, Partial, Transcribed, Translated

from app.models.sources import SegmentSource


@dataclass(frozen=True)
class SegmentId:
    conversation: str
    number: int

    def __str__(self) -> str:
        return f"{self.conversation}:{self.number}"


@dataclass(frozen=True)
class ConversationEvent:
    segment: SegmentId
    record: "Partial | Transcribed | Translated | Folded | TranslationLate"
    started_at: float
    ended_at: float
    sources: tuple[SegmentSource, ...] = ()
    dropped: bool = False
    confidence: float | None = None
    speaker_scores: tuple[float, ...] = ()
    singing: float | None = None


@dataclass(frozen=True)
class TranslationLate:
    """The event's line has waited too long: show it as said, its translation is still coming."""

    target_lang: str


@dataclass(frozen=True)
class ShowWaitingLines:
    """No more translations will reach this participant: show what still waits as said."""


class SegmentTimeline:
    def __init__(self, conversation_id: str):
        self._conversation_id = conversation_id
        self._next_number = 1
        self._started_at: float | None = None
        self._last_ended_at = 0.0
        self._translated_segments: dict[tuple[str, float, str], int] = {}
        self._translated_ends: dict[str, float] = {}

    def stamp(self, record: object, heard_from: float, heard_to: float) -> ConversationEvent | None:
        if isinstance(record, Translated) and not record.original:
            if not record.translation.strip():
                return None
            return self._stamp_stream(record, heard_to)
        if isinstance(record, (Translated, Folded)):
            return self._stamp_stream(record, heard_to)
        if isinstance(record, Partial):
            if self._started_at is None and record.text:
                self._started_at = heard_from
            number = self._next_number
        elif isinstance(record, Transcribed):
            number = self._next_number
            self._next_number += 1
        else:
            return None
        started_at = self._last_ended_at if self._started_at is None else self._started_at
        if isinstance(record, Transcribed):
            self._started_at, self._last_ended_at = None, heard_to
        return ConversationEvent(
            SegmentId(self._conversation_id, number),
            record,
            started_at,
            heard_to,
            confidence=getattr(record, "confidence", None),
            speaker_scores=getattr(record, "speaker_scores", ()),
            singing=getattr(record, "singing", None),
        )

    def _stamp_stream(
        self, record: Translated | Folded, heard_to: float
    ) -> ConversationEvent | None:
        key = (record.target_lang, record.decision_audio_sec, record.original)
        if isinstance(record, Folded):
            number = self._translated_segments.pop(key, None)
            if number is None:
                return None
            if record.translation:
                self._translated_segments[
                    (record.target_lang, record.decision_audio_sec, record.translation)
                ] = number
            started_at = record.decision_audio_sec
        else:
            number = self._next_number
            self._next_number += 1
            horizon = heard_to - 60.0
            self._translated_segments = {
                k: v for k, v in self._translated_segments.items() if k[1] >= horizon
            }
            self._translated_segments[key] = number
            started_at = self._translated_ends.get(record.target_lang, 0.0)
            self._translated_ends[record.target_lang] = heard_to
        return ConversationEvent(
            SegmentId(self._conversation_id, number), record, started_at, heard_to
        )


@dataclass(frozen=True)
class PartialTranscript:
    text: str
    language: str
    seq: int
    translation: str = ""
    committed_translation: str = ""
    target_lang: str = ""

    @classmethod
    def of(cls, event: ConversationEvent) -> Self:
        record = event.record
        return cls(
            text=record.text,
            language=record.language,
            seq=record.seq,
            translation=getattr(record, "translation", ""),
            committed_translation=getattr(record, "committed_translation", ""),
            target_lang=getattr(record, "target_lang", ""),
        )


@dataclass(frozen=True)
class FinalOutput:
    segment: int
    started_at: float
    ended_at: float
    original: str
    translation: str
    language: str
    target_lang: str
    commit_reason: str
    sources: tuple[SegmentSource, ...] = ()
    unclear: bool = False
    speaker: str = ""
    pending: bool = False
    """The translation is still coming, as another final of this segment and target."""
    confidence: float | None = None
    speaker_scores: tuple[float, ...] = ()
    singing: float | None = None

    @classmethod
    def untranslated(cls, event: ConversationEvent, target_lang: str, *, pending: bool) -> Self:
        return replace(cls.of(event), target_lang=target_lang, pending=pending)

    @classmethod
    def of(cls, event: ConversationEvent) -> Self:
        record = event.record
        return cls(
            segment=event.segment.number,
            started_at=event.started_at,
            ended_at=event.ended_at,
            original=record.original,
            translation=getattr(record, "translation", ""),
            language=record.language,
            target_lang=getattr(record, "target_lang", ""),
            commit_reason=record.commit_reason,
            sources=event.sources,
            unclear=bool(getattr(record, "unclear", False)),
            speaker=str(getattr(record, "speaker", "") or ""),
            confidence=event.confidence,
            speaker_scores=event.speaker_scores,
            singing=event.singing,
        )


@dataclass(frozen=True)
class FoldOutput:
    segment: int
    target_lang: str
    original: str
    replacement: str

    @classmethod
    def of(cls, event: ConversationEvent) -> Self:
        record = event.record
        return cls(
            segment=event.segment.number,
            target_lang=record.target_lang,
            original=record.original,
            replacement=record.translation,
        )


@dataclass(frozen=True)
class JoinedConversation:
    conversation_id: str


@dataclass(frozen=True)
class RoomMember:
    id: str
    number: int
    can_speak: bool


@dataclass(frozen=True)
class RoomChanged:
    host_id: str | None
    participants: tuple[RoomMember, ...]

    @classmethod
    def of(cls, host_id: str | None, participants: Iterable) -> Self:
        return cls(
            host_id,
            tuple(RoomMember(p.id, p.number, p.can_speak) for p in participants),
        )


@dataclass(frozen=True)
class ConversationSettingsChanged:
    pass


@dataclass(frozen=True)
class LanguagesChanged:
    languages: object


@dataclass(frozen=True)
class AudioHint:
    hint: str


@dataclass(frozen=True)
class Capacity:
    active: int
    max: int

    @property
    def full(self) -> bool:
        return self.active >= self.max


@dataclass(frozen=True)
class Pong:
    pass


@dataclass(frozen=True)
class SpeechChunk:
    utterance_id: str
    seq: int
    last: bool
    text: str
    sample_rate: int
    audio: str
    voice: str = ""
    matched: bool = False
    fallback: str = ""
    sample_sec: float = 0.0

    @property
    def seconds(self) -> float:
        return len(self.audio) * 3 / 4 / 2 / self.sample_rate


@dataclass(frozen=True)
class SpeechHurried:
    utterance_id: str
    seq: int
    step: int
    starts: list[int]
    end: int


@dataclass(frozen=True)
class SpeechFailed:
    utterance_id: str
    reason: str


@dataclass(frozen=True)
class LineShortened:
    line_id: str
    text: str


@dataclass(frozen=True)
class Closed:
    error: Exception


def is_partial(item: object) -> bool:
    return (
        isinstance(item, ConversationEvent)
        and isinstance(item.record, Partial)
        and not item.dropped
    )
