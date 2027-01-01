import asyncio
from collections.abc import Awaitable
from typing import AsyncIterator, Literal

from dependency_injector.wiring import Provide, inject
from fastapi import APIRouter, Depends, Response, WebSocket

from core.pipeline import describe
from core.utils import langs, logging

from app.api.v1.schema.conversation import (
    AudioHintMessage,
    CapacityMessage,
    ClientMessage,
    ConfigMessage,
    ConversationConfigMessage,
    ConversationId,
    FinalMessage,
    EndLineMessage,
    FinishMessage,
    FoldMessage,
    HelloMessage,
    HurriedMessage,
    Message,
    PartialMessage,
    PingMessage,
    PongMessage,
    ReadyMessage,
    RemoveParticipantMessage,
    RoomMessage,
    SetAllMicsMessage,
    SetMicMessage,
    ShortenedMessage,
    ShortenMessage,
    SpeakMessage,
    SpeechFailedMessage,
    SpeechMessage,
    StartMessage,
    StopMessage,
    StopSpeakingMessage,
    client_message,
)
from app.api.websocket import WebSocketConnectionHandler
from app.containers import Container
from app.models.conversation import (
    AudioHint,
    Capacity,
    ConversationSettingsChanged,
    FinalOutput,
    FoldOutput,
    JoinedConversation,
    PartialTranscript,
    Pong,
    RoomChanged,
    LineShortened,
    SpeechChunk,
    SpeechFailed,
    SpeechHurried,
)
from app.services.conversation import (
    ConversationError,
    ConversationService,
    ConversationSession,
    SessionReplaced,
)
from app.services.build import server_build
from app.services.recording import RecordingService, SessionRecording
from app.config import ServerConfig

log = logging.getLogger(__name__)

router = APIRouter(tags=["conversation"])


@router.websocket("/ws")
@inject
async def conversation(
    websocket: WebSocket,
    service: ConversationService = Depends(Provide[Container.conversation_service]),
    config: ServerConfig = Depends(Provide[Container.server_config]),
    recorder: RecordingService = Depends(Provide[Container.recording_service]),
):
    await ConversationWebSocketConnectionHandler(
        websocket,
        service,
        config,
        recorder,
    ).run()


@router.get("/rooms/{room_code}", status_code=204)
@inject
async def room(
    room_code: ConversationId,
    service: ConversationService = Depends(Provide[Container.conversation_service]),
) -> None:
    service.ensure_open(room_code)


@router.get("/rooms/{room_code}/notes")
@inject
async def notes(
    room_code: ConversationId,
    participant_id: str,
    lang: str,
    format: Literal["json", "markdown"] = "json",
    service: ConversationService = Depends(Provide[Container.conversation_service]),
):
    room_notes = service.notes(room_code, participant_id, langs.norm_code(lang))
    if format == "markdown":
        return Response(room_notes.export_markdown(), media_type="text/markdown; charset=utf-8")
    return room_notes.export_json()


class ConversationWebSocketConnectionHandler(WebSocketConnectionHandler[ClientMessage]):
    def __init__(
        self,
        websocket: WebSocket,
        service: ConversationService,
        config: ServerConfig,
        recorder: RecordingService,
    ):
        super().__init__(websocket, client_message)
        self.service = service
        self.config = config
        self.recorder = recorder
        self.session: ConversationSession
        self.recording: SessionRecording | None = None

    async def run(self) -> None:
        try:
            await super().run()
        finally:
            await self._close_recording()

    async def handle_connect(self) -> None:
        self.session = self.service.open_session()
        self.session.on_replaced = lambda: self.cut(
            SessionReplaced("a newer connection took this seat")
        )
        client = self.websocket.client
        log.info(
            "Client %s connected as participant %s",
            f"{client.host}:{client.port}" if client else "unknown",
            self.session.participant.id,
        )

    async def produce_message(self) -> AsyncIterator[Message]:
        async for message in self._messages():
            if self.recording and not isinstance(message, PongMessage):
                encoded = message.encode()
                encoded.pop("resumeToken", None)
                if isinstance(message, SpeechMessage):
                    pcm_bytes = len(message.audio) * 3 // 4 - message.audio.count("=")
                    encoded["audioSeconds"] = round(pcm_bytes / 2 / message.sample_rate, 3)
                    encoded["audio"] = ""
                self.recording.message("out", encoded, message.facts())
            yield message

    async def _messages(self) -> AsyncIterator[Message]:
        yield HelloMessage(server_config=describe(self.config), build=server_build())

        async for event in self.session.events():
            match event:
                case JoinedConversation():
                    yield ReadyMessage(
                        conversation_id=event.conversation_id,
                        participant_id=self.session.participant.id,
                        recording=self.recording is not None,
                        speech=self.service.speech.ready,
                        shortens=self.service.shortener.ready,
                        resume_token=self.session.resume_token,
                        resumed=self.session.resumed,
                        audio_received=self.session.participant.audio_received,
                    )
                case RoomChanged():
                    yield RoomMessage.of(event)
                case ConversationSettingsChanged():
                    yield ConversationConfigMessage.of(
                        self.session.participant,
                        recording=self.recording is not None,
                    )
                case PartialTranscript():
                    yield PartialMessage.of(event)
                case FinalOutput():
                    yield FinalMessage.of(event)
                case FoldOutput():
                    yield FoldMessage.of(event)
                case AudioHint():
                    yield AudioHintMessage(hint=event.hint)
                case SpeechChunk():
                    yield SpeechMessage.of(event)
                case SpeechFailed():
                    yield SpeechFailedMessage.of(event)
                case LineShortened():
                    yield ShortenedMessage.of(event)
                case Capacity():
                    yield CapacityMessage(active=event.active, max=event.max)
                case Pong():
                    yield PongMessage()

    def answer_at_once(self, message: ClientMessage | bytes) -> bool:
        if not isinstance(message, PingMessage):
            return False
        self.session.answer_ping()
        return True

    async def handle_message(self, message: ClientMessage | bytes) -> None:
        if isinstance(message, StartMessage) and message.resume_token is not None:
            await self.session.resume(message.resume_token, message.conversation_id)
        if isinstance(message, StartMessage):
            self.session.set_device(message.device)
            self.session.participant.takes_late_translations = message.late_translations
        if isinstance(message, StartMessage | ConfigMessage):
            self.session.set_speaker_names(message.speaker_names)
        if isinstance(message, StartMessage | ConfigMessage) and message.recording is not None:
            await self._set_recording(message.recording)
        self._record(message)
        match message:
            case StartMessage():
                await self.session.start(
                    message.conversation_id,
                    must_exist=message.join,
                    resumable=message.resumable,
                    received=message.received,
                    **message.languages(),
                )
                await self.session.set_context(topic=message.topic, glossary=message.glossary)
            case ConfigMessage():
                await self._refusable(
                    self.session.configure(**message.languages()), "config change"
                )
                await self.session.set_context(topic=message.topic, glossary=message.glossary)
            case bytes():
                await self.session.audio(message)
            case SetMicMessage():
                await self._refusable(
                    self.session.set_can_speak(message.participant_id, message.can_speak),
                    "host action",
                )
            case SetAllMicsMessage():
                await self._refusable(
                    self.session.set_everyone_can_speak(message.can_speak), "host action"
                )
            case RemoveParticipantMessage():
                await self._refusable(
                    self.session.remove_participant(message.participant_id), "host action"
                )
            case SpeakMessage():
                self.session.speak(
                    utterance_id=message.utterance_id,
                    text=message.text,
                    language=message.language,
                    rate=message.rate,
                    speaker=message.speaker or "",
                    unfinished=message.unfinished,
                )
            case ShortenMessage():
                self.session.shorten(
                    line_id=message.line_id, text=message.text, language=message.language
                )
            case HurriedMessage():
                self.session.note_hurried(
                    SpeechHurried(
                        utterance_id=message.utterance_id,
                        seq=message.seq,
                        step=message.step,
                        starts=message.starts,
                        end=message.end,
                    )
                )
            case EndLineMessage():
                await self.session.end_line()
            case StopSpeakingMessage():
                self.session.stop_speaking()
            case FinishMessage():
                await self.session.finish()
            case StopMessage():
                await self.session.stop()
                self.stop()

    async def handle_disconnect(self) -> None:
        if await self.session.disconnect():
            self.stop_sending()

    async def _set_recording(self, on: bool) -> None:
        if on and self.recording is None:
            participant = self.session.participant
            self.recording = self.recorder.open(participant.id, participant.device)
        elif not on and self.recording is not None:
            await self._close_recording()
        self.session.set_recording(self.recording is not None)

    async def _close_recording(self) -> None:
        """In a thread: the rows of a long talk take seconds, and the other rooms must not wait."""
        recording, self.recording = self.recording, None
        if recording is not None:
            await asyncio.to_thread(recording.close)

    def _record(self, message: ClientMessage | bytes) -> None:
        if self.recording is None:
            return
        if isinstance(message, bytes):
            self.recording.audio(message)
        else:
            self.recording.message("in", self._without_private_fields(message))

    def _without_private_fields(self, message: ClientMessage) -> dict:
        encoded = message.encode()
        encoded.pop("speakerNames", None)
        encoded.pop("resumeToken", None)
        names = set(self.session.participant.speaker_names.values())
        if names and encoded.get("glossary"):
            encoded["glossary"] = [term for term in encoded["glossary"] if term not in names]
        return encoded

    async def _refusable(self, action: Awaitable[None], what: str) -> None:
        try:
            await action
        except ConversationError as e:
            log.warning("Refused %s (%s): %s", what, e.code, e)
