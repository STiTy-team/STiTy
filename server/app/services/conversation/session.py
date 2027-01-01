from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING

from app.models.conversation import (
    AudioHint,
    Closed,
    Conversation,
    JoinedConversation,
    Overflow,
    Participant,
    Pong,
    SpeechChunk,
    SpeechHurried,
    is_partial,
)
from app.services.coach import MicCoach
from app.services.conversation.errors import ConversationNotStarted, ParticipantTooSlow
from app.services.conversation.seats import Seat
from app.services.conversation.workers import close_workers

if TYPE_CHECKING:
    from app.services.conversation.conversation import ConversationService


class ConversationSession:
    def __init__(
        self,
        service: "ConversationService",
        participant: Participant,
        coach: MicCoach | None = None,
    ):
        self._service = service
        self.participant = participant
        self.conversation: Conversation | None = None
        self._coach = coach
        self.seat: Seat | None = None
        self.resume_token: str | None = None
        self.resumed = False
        self.on_replaced: Callable[[], None] = lambda: None
        self._inbox = participant.inbox
        self._greeting: list[object] = []
        self._missed = 0
        self._shut_out = False

    @property
    def replaced(self) -> bool:
        return self.seat is not None and self.seat.session is not self

    def take_seat(self, seat: Seat, token: str) -> None:
        self.seat, self.resume_token = seat, token

    def replace(self) -> None:
        self.on_replaced()

    def answer_ping(self) -> None:
        self._inbox.put(Pong())

    async def resume(self, token: str, conversation_id: str | None) -> None:
        """Takes back the seat `token` stands for; without one, `start` joins as usual."""
        if self.conversation is not None:
            return
        seat = await self._service.resume(self, token, conversation_id)
        if seat is None:
            return
        self.take_seat(seat, token)
        self.participant, self.conversation = seat.participant, seat.conversation
        self.resumed = True

    async def start(
        self,
        conversation_id: str | None,
        *,
        must_exist: bool,
        lang: str,
        target_lang: str,
        lang_map: object | None,
        resumable: bool = False,
        received: int = 0,
    ) -> None:
        self._service.stop_waiting(self)
        if self._inbox is not self.participant.inbox:
            if not self.participant.understands(lang, target_lang, lang_map):
                await self.configure(lang=lang, target_lang=target_lang, lang_map=lang_map)
            self._greet(received)
            return
        if self.conversation is not None:
            await self.configure(lang=lang, target_lang=target_lang, lang_map=lang_map)
            return
        self.participant.set_languages(lang, target_lang, lang_map)
        self.conversation = await self._service.join(
            self.participant,
            conversation_id,
            must_exist=must_exist,
            resumable_by=self if resumable else None,
        )

    def _greet(self, received: int) -> None:
        """Ends the inbox this connection started with; `events` then moves on to the seat's."""
        self._greeting = [
            JoinedConversation(self.conversation.id),
            self.conversation.room,
            *self.participant.lines_after(received),
        ]
        self._missed = len(self.participant.inbox)
        self._inbox.end()

    async def configure(
        self,
        *,
        lang: str | None,
        target_lang: str | None,
        lang_map: object | None,
    ) -> None:
        conversation = self._started()
        async with conversation.lock:
            wanted = self.participant.after_change(lang, target_lang, lang_map)
            await self._service.start_translators(conversation, wanted.reads)
            conversation.change_languages(self.participant, lang, target_lang, lang_map)
            unused = conversation.detach_unused_translation_workers()
        await close_workers(unused)

    async def audio(self, pcm: bytes) -> None:
        conversation = self._started()
        if self.replaced:
            return
        self.participant.audio_received += len(pcm)
        if not self.participant.can_speak:
            return
        if self.participant.channel is None:
            await self._service.open_channel(conversation, self.participant)
        conversation.push_audio(self.participant, pcm)
        if self._coach is not None:
            hint = self._coach.hear(pcm)
            if hint is not None:
                self.participant.inbox.put(AudioHint(hint))

    def set_device(self, device: dict | None) -> None:
        self.participant.device = device

    def set_speaker_names(self, names: dict[str, str] | None) -> None:
        if names is not None:
            self.participant.speaker_names = names

    def set_recording(self, recording: bool) -> None:
        self.participant.recording = recording

    async def set_context(self, *, topic: str | None = None, glossary: list[str] | None = None) -> None:
        if topic is None and glossary is None:
            return
        conversation = self._started()
        async with conversation.lock:
            if conversation.is_host(self.participant):
                conversation.set_context(topic=topic, glossary=glossary)

    async def end_line(self) -> None:
        conversation = self._started()
        async with conversation.lock:
            if not self.replaced:
                conversation.end_line(self.participant)

    async def set_can_speak(self, participant_id: str, can_speak: bool) -> None:
        await self._service.set_can_speak(
            self._started(), self.participant, participant_id, can_speak
        )

    async def set_everyone_can_speak(self, can_speak: bool) -> None:
        await self._service.set_everyone_can_speak(self._started(), self.participant, can_speak)

    async def remove_participant(self, participant_id: str) -> None:
        await self._service.remove_participant(self._started(), self.participant, participant_id)

    def speak(
        self,
        *,
        utterance_id: str,
        text: str,
        language: str,
        rate: float,
        speaker: str,
        unfinished: bool = False,
    ) -> None:
        voices = self._started().voices
        self._service.speech.speak(
            self.participant.id,
            self.participant.inbox,
            utterance_id=utterance_id,
            text=text,
            language=language,
            rate=rate,
            voice=voices.key(speaker) if voices is not None else "",
            unfinished=unfinished,
        )

    def shorten(self, *, line_id: str, text: str, language: str) -> None:
        self._started()
        self._service.shortener.ask(
            self.participant.id,
            self.participant.inbox,
            line_id=line_id,
            text=text,
            language=language,
        )

    def note_hurried(self, hurried: SpeechHurried) -> None:
        echo = self._started().echo
        if echo is not None:
            echo.note_hurried(hurried, self.participant.id)

    def stop_speaking(self) -> None:
        self._service.speech.stop_speaking(self.participant.id)

    async def finish(self) -> None:
        conversation = self._started()
        async with conversation.lock:
            worker = conversation.close_channel(self.participant)
        await close_workers([worker])
        await conversation.settle_translations()

    async def stop(self) -> None:
        if self.replaced:
            return
        if self.seat is not None:
            self.seat.leaving = True
        if self.conversation is not None:
            await self.finish()
        await self.leave()

    async def leave(self) -> None:
        self.stop_speaking()
        if self.conversation is None:
            self.participant.inbox.end()
            return
        await self._service.leave(self.conversation, self.participant)

    async def disconnect(self) -> bool:
        """The connection ended. True when the seat stays, here or with a newer connection."""
        self._service.stop_waiting(self)
        if self.replaced:
            return True
        if self.seat is not None and not self._shut_out:
            self.stop_speaking()
            if await self._service.hold(self.seat, self):
                return True
        await self.leave()
        return False

    async def events(self) -> AsyncIterator[object]:
        try:
            while True:
                item = await self._inbox.get()
                if item is None:
                    if self._inbox is self.participant.inbox:
                        return
                    self._inbox = self.participant.inbox
                    for event in self._greeting:
                        yield event
                    continue
                if self._missed:
                    self._missed -= 1
                    if is_partial(item):
                        continue
                if isinstance(item, Closed):
                    self._shut_out = True
                    raise item.error
                if isinstance(item, SpeechChunk) and self.conversation is not None:
                    if self.conversation.audio is not None:
                        self.conversation.audio.note_voice(self.participant.id, item.seconds)
                    if self.conversation.echo is not None:
                        self.conversation.echo.note_sent(item, self.participant.id)
                events = self.participant.delivery.accept(item)
                if self.seat is not None:
                    self.participant.remember(events)
                for event in events:
                    yield event
        except Overflow as e:
            self._shut_out = True
            raise ParticipantTooSlow(f"participant {self.participant.id} is too slow") from e

    def _started(self) -> Conversation:
        if self.conversation is None:
            raise ConversationNotStarted("send start first")
        return self.conversation
