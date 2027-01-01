import asyncio
import secrets
import uuid
from collections.abc import Awaitable

from core.pipeline import RunsPer, build_processor, stages_of
from core.utils import clock, logging

from app.config import ServerConfig
from app.models.audio import ConversationAudio
from app.models.conversation import Capacity, Conversation, Inbox, Participant, Worker, is_partial
from app.services.coach import MicCoach
from app.services.conversation.errors import (
    AudioFailed,
    ConversationClosed,
    ConversationError,
    ConversationNotFound,
    NotRoomHost,
    RemovedFromRoom,
    RoomEnded,
    ServerFull,
    ServerShutdown,
)
from app.services.conversation.seats import Seat, Seats
from app.services.conversation.session import ConversationSession
from app.services.copilot import CopilotCollector, MeetingCopilotSidecar
from app.services.echo import RoomEcho
from app.services.recording import RecordingService
from app.services.speech import LineShortener, RoomVoices, SpeechService
from app.services.conversation.workers import (
    TranscriptionWorker,
    TranslationWorker,
    close_workers,
    finish_within,
    worker_health,
)

log = logging.getLogger(__name__)

ROOM_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
ROOM_CODE_LENGTH = 6
SHUTDOWN_SEC = 5.0


class ConversationService:
    def __init__(
        self,
        config: ServerConfig,
        recorder: RecordingService | None = None,
        speech: SpeechService | None = None,
        shortener: LineShortener | None = None,
    ):
        self.config = config
        self.speech = speech or SpeechService(config.tts)
        self.shortener = shortener or LineShortener(None)
        self._recorder = recorder
        stages = stages_of(config)
        self._transcription_stage = next(s for s in stages if s.runs_per == RunsPer.ROOM)
        self._translation_stage = next(
            (s for s in stages if s.runs_per == RunsPer.TARGET_LANG), None
        )
        self.conversations: dict[str, Conversation] = {}
        self._tasks: set[asyncio.Task] = set()
        self._seats = Seats()
        self._waiting: set[ConversationSession] = set()
        self._was_full = False

    async def load_models(self) -> None:
        log.info("Loading models for pipeline [%s]", self.config.stity.pipeline.name)
        started = clock.monotonic()
        for stage in (self._transcription_stage, self._translation_stage):
            if stage is not None:
                await (await build_processor(self.config, stage)).close()
        log.info("Loaded models in %.1fs", clock.elapsed_since(started))

    def open_session(self) -> ConversationSession:
        participant = Participant(
            id=str(uuid.uuid4()),
            inbox=Inbox(droppable=is_partial),
            expects_translations=self._translation_stage is not None,
        )
        coach = MicCoach() if self.config.audio_hints.enabled else None
        session = ConversationSession(self, participant, coach)
        self._waiting.add(session)
        if self.capacity is not None:
            participant.inbox.put(self.capacity)
        return session

    def stop_waiting(self, session: ConversationSession) -> None:
        self._waiting.discard(session)

    @property
    def capacity(self) -> Capacity | None:
        """None without a limit. A room whose members are all away still counts."""
        limit = self.config.rooms.max_open
        if limit is None:
            return None
        return Capacity(sum(c.is_open for c in self.conversations.values()), limit)

    def _announce_capacity(self) -> None:
        capacity = self.capacity
        if capacity is None or capacity.full == self._was_full:
            return
        self._was_full = capacity.full
        for session in self._waiting:
            session.participant.inbox.put(capacity)

    def ensure_open(self, conversation_id: str | None) -> None:
        if self._find_open(conversation_id) is None:
            raise ConversationNotFound(f"{conversation_id} does not exist")

    def notes(self, conversation_id: str, participant_id: str, lang: str) -> MeetingCopilotSidecar:
        conversation = self._find_open(conversation_id)
        if (
            conversation is None
            or conversation.copilot is None
            or participant_id not in conversation.participants
        ):
            raise ConversationNotFound(f"no notes for {conversation_id}")
        return conversation.copilot.notes(
            lang,
            topic=conversation.topic or "",
            speaker_names=conversation.participants[participant_id].speaker_names,
        )

    def stats(self) -> dict:
        open_rooms = [c for c in self.conversations.values() if c.is_open]
        workers = [w for c in open_rooms for w in c.translation_workers.values()]
        return {
            "active_rooms": len(open_rooms),
            "active_participants": sum(len(c.participants) for c in open_rooms),
            "transcription_workers": sum(1 for c in open_rooms if c.transcription_worker is not None),
            "translation_workers": len(workers),
            "degraded_translators": sum(1 for w in workers if getattr(w, "degraded", False)),
            "fallback_calls": sum(int(getattr(w, "fallback_calls", 0) or 0) for w in workers),
            **self.speech.stats(),
        }

    def worker_health(self) -> dict:
        return worker_health(c for c in self.conversations.values() if c.is_open)

    async def join(
        self,
        participant: Participant,
        conversation_id: str | None,
        *,
        must_exist: bool = False,
        resumable_by: ConversationSession | None = None,
    ) -> Conversation:
        conversation = self._get_conversation(conversation_id, must_exist=must_exist)
        try:
            async with conversation.lock:
                if not conversation.is_open:
                    raise ConversationClosed(f"{conversation.id} is closed")
                if resumable_by is not None and self.config.resume.hold_sec > 0:
                    resumable_by.take_seat(
                        *self._seats.issue(conversation, participant, resumable_by)
                    )
                await self.start_translators(conversation, participant.reads)
                conversation.add(participant)
                unused = conversation.detach_unused_translation_workers()
        except Exception:
            await self.leave(conversation, participant)
            if not conversation.participants:
                await self.close(conversation)
            raise
        await close_workers(unused)

        log.info(
            "Participant %s joined conversation %s (lang: %s, target: %s, map: %s)",
            participant.id,
            conversation.id,
            participant.lang or "auto",
            participant.target_lang or "-",
            participant.lang_map or "-",
        )
        return conversation

    async def resume(
        self, session: ConversationSession, token: str, conversation_id: str | None
    ) -> Seat | None:
        """Gives the seat to `session`, taking it from a connection that still holds it."""
        seat = self._seats.find(token)
        if seat is None or conversation_id not in (None, seat.conversation.id):
            return None
        conversation, participant = seat.conversation, seat.participant
        if seat.leaving:
            if conversation.is_host(participant):
                self._free_code(conversation)
            return None
        async with conversation.lock:
            if not (self._seats.has(seat) and conversation.is_open) or seat.leaving:
                return None
            self._seats.keep(seat.key)
            previous, seat.session = seat.session, session
            if previous is not None:
                previous.replace()
            self.speech.stop_speaking(participant.id)
            conversation.welcome_back(participant)
        log.info("Participant %s came back to conversation %s", participant.id, conversation.id)
        return seat

    async def hold(self, seat: Seat, session: ConversationSession) -> bool:
        """Keeps the seat of a connection that ended without `stop`; False if it can't be kept."""
        conversation, participant = seat.conversation, seat.participant
        async with conversation.lock:
            if seat.session is not session:
                return True
            if not (self._seats.has(seat) and conversation.is_open) or seat.leaving:
                return False
            seat.session = None
            conversation.hold(participant)
            hold_sec = self.config.resume.hold_sec
            self._seats.after(hold_sec, seat.key, lambda: self._give_up(seat))
        log.info(
            "Participant %s lost the connection to conversation %s; keeping the seat for %gs",
            participant.id,
            conversation.id,
            hold_sec,
        )
        return True

    def _give_up(self, seat: Seat) -> None:
        self._seats.drop(seat.participant)
        self._spawn(self.leave(seat.conversation, seat.participant, stayed_away=True))

    async def leave(
        self, conversation: Conversation, participant: Participant, *, stayed_away: bool = False
    ) -> None:
        self._seats.drop(participant)
        async with conversation.lock:
            if participant.id not in conversation.participants:
                return
            host_left = conversation.is_host(participant) and not (
                stayed_away and conversation.hand_over(participant)
            )
            workers = conversation.remove(participant)
        await close_workers(workers)
        log.info("Participant %s left conversation %s", participant.id, conversation.id)
        if not conversation.participants:
            await self.close(conversation)
        elif host_left:
            await self.close(conversation, RoomEnded("the host left"))

    async def set_can_speak(
        self, conversation: Conversation, host: Participant, participant_id: str, can_speak: bool
    ) -> None:
        async with conversation.lock:
            self._ensure_host(conversation, host)
            participant = conversation.participants.get(participant_id)
            if participant is None:
                return
            worker = conversation.set_can_speak(participant, can_speak)
        await close_workers([worker])

    async def set_everyone_can_speak(
        self, conversation: Conversation, host: Participant, can_speak: bool
    ) -> None:
        async with conversation.lock:
            self._ensure_host(conversation, host)
            workers = conversation.set_everyone_can_speak(can_speak)
        await close_workers(workers)

    async def remove_participant(
        self, conversation: Conversation, host: Participant, participant_id: str
    ) -> None:
        async with conversation.lock:
            self._ensure_host(conversation, host)
            participant = conversation.participants.get(participant_id)
            if participant is None or participant is host:
                return
            conversation.dismiss(participant, RemovedFromRoom("removed by the host"))
            self._seats.refuse(participant, RemovedFromRoom, self.config.resume.hold_sec)
        if participant.away:
            await self.leave(conversation, participant)

    async def close(
        self, conversation: Conversation, error: ConversationError | None = None
    ) -> None:
        async with conversation.lock:
            if not conversation.is_open:
                return
            workers = conversation.start_closing()
            for participant in conversation.participants.values():
                if isinstance(error, RoomEnded):
                    self._seats.refuse(participant, RoomEnded, self.config.resume.hold_sec)
                else:
                    self._seats.drop(participant)
        await close_workers(workers)
        self._forget_voices(conversation)
        conversation.dismiss_participants(error)
        self._free_code(conversation)
        self._announce_capacity()
        reason = error.code if error is not None else "empty"
        log.info("Closed conversation %s (reason: %s)", conversation.id, reason)

    async def close_all(self) -> None:
        log.info("Closing %d open conversation(s)", len(self.conversations))
        error = ServerShutdown("server is shutting down")
        await finish_within(
            SHUTDOWN_SEC, [self.close(c, error) for c in list(self.conversations.values())]
        )
        log.info("Closed conversation service")

    async def open_channel(self, conversation: Conversation, participant: Participant) -> None:
        async with conversation.lock:
            allowed = conversation.is_open and participant.can_speak
            if participant.channel is not None or not allowed:
                return
            if conversation.transcription_worker is None:
                conversation.audio = ConversationAudio()
                self._forget_voices(conversation)
                if self.speech.matches_speakers:
                    conversation.voices = RoomVoices(self.speech)
                if self.config.tts.enabled and self.config.tts.drop_echo:
                    conversation.echo = RoomEcho(
                        conversation.audio,
                        conversation.echo,
                        recover_bargein=self.config.tts.recover_echo_bargein,
                    )
                conversation.transcription_worker = TranscriptionWorker(
                    conversation,
                    await build_processor(self.config, self._transcription_stage),
                    on_fail=lambda: self._spawn(
                        self.close(conversation, AudioFailed("audio pipeline failed"))
                    ),
                    room_recorder=self._recorder.for_room(conversation) if self._recorder else None,
                    voices=conversation.voices,
                    echo=conversation.echo,
                )
            conversation.open_channel(participant)

    async def start_translators(self, conversation: Conversation, reads: set[str]) -> None:
        """Before anyone waits for them, so no line ends without a translator having heard it."""
        if self._translation_stage is not None:
            for lang in conversation.untranslated(reads):
                conversation.translation_workers[lang] = TranslationWorker(
                    conversation,
                    lang,
                    await build_processor(self.config, self._translation_stage),
                    copilot=conversation.copilot,
                    speech=self.speech,
                )

    @staticmethod
    def _forget_voices(conversation: Conversation) -> None:
        if conversation.voices is not None:
            conversation.voices.close()
            conversation.voices = None

    def _get_conversation(self, conversation_id: str | None, *, must_exist: bool) -> Conversation:
        if must_exist:
            self.ensure_open(conversation_id)
        existing = self._find_open(conversation_id)
        if existing is not None:
            return existing
        if self.capacity is not None and self.capacity.full:
            log.warning("Refused a new room: all %d are in use", self.capacity.max)
            raise ServerFull("the server is full")
        conversation = Conversation(
            id=conversation_id or self._new_room_code(),
            copilot=CopilotCollector() if self.config.copilot.enabled else None,
        )
        self.conversations[conversation.id] = conversation
        log.info("Opened conversation %s", conversation.id)
        self._announce_capacity()
        return conversation

    def _free_code(self, conversation: Conversation) -> None:
        if self.conversations.get(conversation.id) is conversation:
            del self.conversations[conversation.id]

    def _find_open(self, conversation_id: str | None) -> Conversation | None:
        conversation = self.conversations.get(conversation_id) if conversation_id else None
        return conversation if conversation is not None and conversation.is_open else None

    def _ensure_host(self, conversation: Conversation, participant: Participant) -> None:
        if not conversation.is_host(participant):
            raise NotRoomHost(f"{participant.id} is not the host of {conversation.id}")

    def _new_room_code(self) -> str:
        while True:
            code = "".join(secrets.choice(ROOM_CODE_ALPHABET) for _ in range(ROOM_CODE_LENGTH))
            if code not in self.conversations:
                return code

    def _spawn(self, work: Awaitable[None]) -> None:
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
