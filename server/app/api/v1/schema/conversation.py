from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
)
from pydantic.alias_generators import to_camel

from core.utils import clock

from app.models.conversation import (
    FinalOutput,
    FoldOutput,
    Participant,
    PartialTranscript,
    RoomChanged,
    LineShortened,
    SpeechChunk,
    SpeechFailed,
)


ConversationId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$", max_length=64)]


DEVICE_FIELDS = ("platform", "version", "model", "headset", "build")
DEVICE_VALUE_LENGTH = 64
MAX_TOPIC_LENGTH = 120
MAX_GLOSSARY_TERMS = 32
MAX_GLOSSARY_TERM_LENGTH = 48
MAX_SPEAKER_NAMES = 32
MAX_SPEAKER_NAME_LENGTH = 48
MAX_RESUME_TOKEN_LENGTH = 128


def _clean_topic(value: object) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split())[:MAX_TOPIC_LENGTH]
    return text


def _clean_glossary(value: object) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        return None
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        term = " ".join(str(item).split())[:MAX_GLOSSARY_TERM_LENGTH]
        if term and term not in seen:
            seen.add(term)
            out.append(term)
            if len(out) >= MAX_GLOSSARY_TERMS:
                break
    return out


def _clean_speaker_names(value: object) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None
    out: dict[str, str] = {}
    for label, name in value.items():
        label = " ".join(str(label).split())[:MAX_SPEAKER_NAME_LENGTH]
        name = " ".join(str(name or "").split())[:MAX_SPEAKER_NAME_LENGTH]
        if label and name:
            out[label] = name
            if len(out) >= MAX_SPEAKER_NAMES:
                break
    return out


class Message(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")

    def encode(self) -> dict:
        return self.model_dump(by_alias=True)

    def facts(self) -> dict:
        """What only a recording keeps: how the server came to this message."""
        return {}


class LanguageMessage(Message):
    def languages(self) -> dict:
        return self.model_dump(include={"lang", "target_lang", "lang_map"})


class StartMessage(LanguageMessage):
    type: Literal["start"]
    conversation_id: ConversationId | None = None
    join: bool = False
    device: dict | None = None
    lang: str = "auto"
    target_lang: str = ""
    lang_map: dict | None = None
    recording: bool = False
    late_translations: bool = False
    topic: str | None = None
    glossary: list[str] | None = None
    speaker_names: dict[str, str] | None = None
    resumable: bool = False
    resume_token: str | None = Field(default=None, repr=False)
    received: int = 0

    @field_validator("resume_token", mode="before")
    @classmethod
    def _ignore_malformed_token(cls, value: object) -> str | None:
        return value if isinstance(value, str) and 0 < len(value) <= MAX_RESUME_TOKEN_LENGTH else None

    @field_validator("received", mode="before")
    @classmethod
    def _ignore_malformed_count(cls, value: object) -> int:
        return value if type(value) is int and value > 0 else 0

    @field_validator("topic", mode="before")
    @classmethod
    def _validate_topic(cls, value: object) -> str | None:
        return _clean_topic(value)

    @field_validator("glossary", mode="before")
    @classmethod
    def _validate_glossary(cls, value: object) -> list[str] | None:
        return _clean_glossary(value)

    @field_validator("speaker_names", mode="before")
    @classmethod
    def _validate_speaker_names(cls, value: object) -> dict[str, str] | None:
        return _clean_speaker_names(value)

    @field_validator("device", mode="before")
    @classmethod
    def _keep_known_device_fields(cls, device: object) -> dict | None:
        if not isinstance(device, dict):
            return None
        return {
            key: value if isinstance(value, bool) else str(value)[:DEVICE_VALUE_LENGTH]
            for key, value in device.items()
            if key in DEVICE_FIELDS and value is not None
        }


class ConfigMessage(LanguageMessage):
    type: Literal["config"]
    lang: str | None = None
    target_lang: str | None = None
    lang_map: dict | None = None
    recording: bool | None = None
    topic: str | None = None
    glossary: list[str] | None = None
    speaker_names: dict[str, str] | None = None

    @field_validator("topic", mode="before")
    @classmethod
    def _validate_topic(cls, value: object) -> str | None:
        return _clean_topic(value)

    @field_validator("glossary", mode="before")
    @classmethod
    def _validate_glossary(cls, value: object) -> list[str] | None:
        return _clean_glossary(value)

    @field_validator("speaker_names", mode="before")
    @classmethod
    def _validate_speaker_names(cls, value: object) -> dict[str, str] | None:
        return _clean_speaker_names(value)


class FinishMessage(Message):
    type: Literal["finish"]


class StopMessage(Message):
    type: Literal["stop"]


class PingMessage(Message):
    type: Literal["ping"]


class SetMicMessage(Message):
    type: Literal["set_mic"]
    participant_id: str
    can_speak: bool


class SetAllMicsMessage(Message):
    type: Literal["set_all_mics"]
    can_speak: bool


class RemoveParticipantMessage(Message):
    type: Literal["remove_participant"]
    participant_id: str


class SpeakMessage(Message):
    model_config = ConfigDict(coerce_numbers_to_str=True)

    type: Literal["speak"]
    utterance_id: str
    text: str
    language: str
    rate: float = 1.0
    speaker: str | None = None
    unfinished: bool = False


class ShortenMessage(Message):
    model_config = ConfigDict(coerce_numbers_to_str=True)

    type: Literal["shorten"]
    line_id: str
    text: str
    language: str


class HurriedMessage(Message):
    model_config = ConfigDict(coerce_numbers_to_str=True)

    type: Literal["hurried"]
    utterance_id: str
    seq: int = Field(ge=0)
    step: int = Field(gt=0, le=48_000)
    starts: list[Annotated[int, Field(ge=0)]] = Field(min_length=1, max_length=5_000)
    end: int = Field(ge=0)


class EndLineMessage(Message):
    type: Literal["end_line"]


class StopSpeakingMessage(Message):
    type: Literal["stop_speaking"]


ClientMessage = Annotated[
    StartMessage
    | ConfigMessage
    | FinishMessage
    | StopMessage
    | PingMessage
    | SetMicMessage
    | SetAllMicsMessage
    | RemoveParticipantMessage
    | SpeakMessage
    | ShortenMessage
    | HurriedMessage
    | EndLineMessage
    | StopSpeakingMessage,
    Field(discriminator="type"),
]

client_message = TypeAdapter(ClientMessage)


class HelloMessage(Message):
    type: Literal["hello"] = "hello"
    message: str = "STiTy Server"
    server_config: dict
    build: str = ""


class ReadyMessage(Message):
    type: Literal["ready"] = "ready"
    message: str = "Ready to receive audio"
    conversation_id: ConversationId
    participant_id: str
    recording: bool
    speech: bool = False
    shortens: bool = False
    hurries: bool = True
    ends_lines: bool = True
    resume_token: str | None = Field(default=None, repr=False)
    resumed: bool = False
    audio_received: int = 0


class CapacityMessage(Message):
    type: Literal["capacity"] = "capacity"
    active: int
    max: int


class PongMessage(Message):
    type: Literal["pong"] = "pong"


class SpeechMessage(Message):
    type: Literal["speech"] = "speech"
    utterance_id: str
    seq: int
    last: bool
    text: str
    sample_rate: int
    audio: str
    voice: str = Field(default="", exclude=True)
    matched: bool = Field(default=False, exclude=True)
    fallback: str = Field(default="", exclude=True)
    sample_sec: float = Field(default=0.0, exclude=True)

    def facts(self) -> dict:
        return {
            "voice": self.voice,
            "matched": self.matched,
            "fallback": self.fallback,
            "sampleSec": self.sample_sec,
        }

    @classmethod
    def of(cls, chunk: SpeechChunk) -> Self:
        return cls(
            utterance_id=chunk.utterance_id,
            seq=chunk.seq,
            last=chunk.last,
            text=chunk.text,
            sample_rate=chunk.sample_rate,
            audio=chunk.audio,
            voice=chunk.voice,
            matched=chunk.matched,
            fallback=chunk.fallback,
            sample_sec=chunk.sample_sec,
        )


class SpeechFailedMessage(Message):
    type: Literal["speech_failed"] = "speech_failed"
    utterance_id: str
    reason: str

    @classmethod
    def of(cls, failure: SpeechFailed) -> Self:
        return cls(utterance_id=failure.utterance_id, reason=failure.reason)


class ShortenedMessage(Message):
    type: Literal["shortened"] = "shortened"
    line_id: str
    text: str

    @classmethod
    def of(cls, line: LineShortened) -> Self:
        return cls(line_id=line.line_id, text=line.text)


class RoomParticipantMessage(Message):
    id: str
    number: int
    can_speak: bool


class RoomMessage(Message):
    type: Literal["room"] = "room"
    host_id: str | None
    participants: list[RoomParticipantMessage]

    @classmethod
    def of(cls, event: RoomChanged) -> Self:
        return cls(
            host_id=event.host_id,
            participants=[
                RoomParticipantMessage(id=p.id, number=p.number, can_speak=p.can_speak)
                for p in event.participants
            ],
        )


class ConversationConfigMessage(Message):
    type: Literal["config_ok"] = "config_ok"
    lang: str
    target_lang: str
    lang_map: dict[str, list[str]]
    recording: bool

    @classmethod
    def of(cls, participant: Participant, recording: bool) -> Self:
        return cls(
            lang=participant.lang or "auto",
            target_lang=participant.target_lang,
            lang_map={source: list(targets) for source, targets in participant.lang_map.items()},
            recording=recording,
        )


class PartialMessage(Message):
    type: Literal["partial"] = "partial"
    text: str
    language: str
    seq: int
    translation: str | None = None
    committed_translation: str | None = None
    target_lang: str | None = None

    def encode(self) -> dict:
        return self.model_dump(by_alias=True, exclude_none=True)

    @classmethod
    def of(cls, transcript: PartialTranscript) -> Self:
        has_target = bool(transcript.target_lang)
        return cls(
            text=transcript.text,
            language=transcript.language,
            seq=transcript.seq,
            translation=transcript.translation if has_target else None,
            committed_translation=transcript.committed_translation if has_target else None,
            target_lang=transcript.target_lang or None,
        )


class SourceMessage(Message):
    participant_id: str
    share: float


class FinalMessage(Message):
    type: Literal["final"] = "final"
    segment_id: int
    start: str
    end: str
    original: str
    translation: str
    language: str
    target_lang: str
    commit_reason: str
    unclear: bool = False
    pending: bool | None = None
    speaker: str | None = None
    sources: list[SourceMessage] = []
    confidence: float | None = Field(default=None, exclude=True)
    speaker_scores: list[float] = Field(default=[], exclude=True)
    singing: float | None = Field(default=None, exclude=True)

    def facts(self) -> dict:
        return {
            "confidence": self.confidence,
            "speakerScores": self.speaker_scores,
            "singing": self.singing,
        }

    def encode(self) -> dict:
        return self.model_dump(by_alias=True, exclude_none=True)

    @classmethod
    def of(cls, transcript: FinalOutput) -> Self:
        return cls(
            segment_id=transcript.segment,
            start=clock.format_duration(transcript.started_at),
            end=clock.format_duration(transcript.ended_at),
            original=transcript.original,
            translation=transcript.translation,
            language=transcript.language,
            target_lang=transcript.target_lang,
            commit_reason=transcript.commit_reason,
            unclear=transcript.unclear,
            pending=transcript.pending or None,
            speaker=transcript.speaker or None,
            sources=[
                SourceMessage(participant_id=s.participant_id, share=s.share)
                for s in transcript.sources
            ],
            confidence=transcript.confidence,
            speaker_scores=list(transcript.speaker_scores),
            singing=transcript.singing,
        )


class AudioHintMessage(Message):
    type: Literal["audio_hint"] = "audio_hint"
    hint: str


class FoldMessage(Message):
    type: Literal["fold"] = "fold"
    segment_id: int
    target_lang: str
    original: str
    replacement: str

    @classmethod
    def of(cls, fold: "FoldOutput") -> Self:
        return cls(
            segment_id=fold.segment,
            target_lang=fold.target_lang,
            original=fold.original,
            replacement=fold.replacement,
        )
