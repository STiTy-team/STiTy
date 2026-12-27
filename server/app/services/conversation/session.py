from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from app.models.conversation import (
    AudioHint,
    Closed,
    Conversation,
    Overflow,
    Participant,
    SpeechChunk,
)
from app.services.coach import MicCoach
from app.services.conversation.errors import ConversationNotStarted, ParticipantTooSlow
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

    async def start(
        self,
        conversation_id: str | None,
        *,
        must_exist: bool,
        lang: str,
        target_lang: str,
        lang_map: object | None,
    ) -> None:
        if self.conversation is not None:
            await self.configure(lang=lang, target_lang=target_lang, lang_map=lang_map)
            return
        self.participant.set_languages(lang, target_lang, lang_map)
        self.conversation = await self._service.join(
            self.participant, conversation_id, must_exist=must_exist
        )

    async def configure(
        self,
        *,
        lang: str | None,
        target_lang: str | None,
        lang_map: object | None,
    ) -> None:
        conversation = self._started()
        async with conversation.lock:
            conversation.change_languages(self.participant, lang, target_lang, lang_map)
            unused = await self._service.sync_translation_workers(conversation)
        await close_workers(unused)

    async def audio(self, pcm: bytes) -> None:
        conversation = self._started()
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
            conversation.set_context(topic=topic, glossary=glossary)

    async def set_can_speak(self, participant_id: str, can_speak: bool) -> None:
        await self._service.set_can_speak(
            self._started(), self.participant, participant_id, can_speak
        )

    async def set_everyone_can_speak(self, can_speak: bool) -> None:
        await self._service.set_everyone_can_speak(self._started(), self.participant, can_speak)

    async def remove_participant(self, participant_id: str) -> None:
        await self._service.remove_participant(self._started(), self.participant, participant_id)

    def speak(
        self, *, utterance_id: str, text: str, language: str, rate: float, speaker: str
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
        )

    def stop_speaking(self) -> None:
        self._service.speech.stop_speaking(self.participant.id)

    async def finish(self) -> None:
        conversation = self._started()
        async with conversation.lock:
            worker = conversation.close_channel(self.participant)
        await close_workers([worker])
        await conversation.settle_translations()

    async def stop(self) -> None:
        if self.conversation is not None:
            await self.finish()
        await self.leave()

    async def leave(self) -> None:
        self.stop_speaking()
        if self.conversation is None:
            self.participant.inbox.end()
            return
        await self._service.leave(self.conversation, self.participant)

    async def events(self) -> AsyncIterator[object]:
        try:
            while (item := await self.participant.inbox.get()) is not None:
                if isinstance(item, Closed):
                    raise item.error
                if isinstance(item, SpeechChunk) and self.conversation is not None:
                    if self.conversation.echo is not None:
                        self.conversation.echo.note_sent(item)
                for event in self.participant.delivery.accept(item):
                    yield event
        except Overflow as e:
            raise ParticipantTooSlow(f"participant {self.participant.id} is too slow") from e

    def _started(self) -> Conversation:
        if self.conversation is None:
            raise ConversationNotStarted("send start first")
        return self.conversation
