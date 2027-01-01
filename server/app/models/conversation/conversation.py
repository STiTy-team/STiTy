import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from core.utils import clock
from core.utils.audio import SAMPLING_RATE

from app.models.audio import ConversationAudio
from app.models.conversation.events import (
    Closed,
    ConversationEvent,
    ConversationSettingsChanged,
    JoinedConversation,
    LanguagesChanged,
    RoomChanged,
    SegmentTimeline,
    ShowWaitingLines,
)
from app.models.conversation.feed import Feed, Inbox
from app.models.conversation.participant import Participant


LINE_END_SEC = 1.5
RECENTLY_HEARD_SEC = 1.0
LINE_END = bytes(int(LINE_END_SEC * SAMPLING_RATE) * 2)


class ConversationState(StrEnum):
    OPEN = "open"
    CLOSING = "closing"


class Worker(Protocol):
    async def close(self) -> None: ...


class SettlingWorker(Worker, Protocol):
    async def settle(self) -> None: ...


SETTLE_SEC = 1.5
"""Under the 2 s the app waits after `stop`, so lines without a translation still reach it."""


@dataclass
class Conversation:
    id: str
    state: ConversationState = ConversationState.OPEN
    participants: dict[str, Participant] = field(default_factory=dict)
    audio: ConversationAudio | None = None
    transcription_worker: Worker | None = None
    finishing_worker: Worker | None = None
    translation_workers: dict[str, SettlingWorker] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    host_id: str | None = None
    new_participants_can_speak: bool = True
    topic: str | None = None
    glossary: tuple[str, ...] | None = None
    copilot: object | None = None
    voices: object | None = None
    echo: object | None = None
    _joined: int = field(default=0, init=False, repr=False)
    _timeline: SegmentTimeline = field(init=False, repr=False)
    _feed: Feed = field(default_factory=Feed, init=False, repr=False)
    _translation_feeds: dict[str, Feed] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._timeline = SegmentTimeline(self.id)

    @property
    def is_open(self) -> bool:
        return self.state == ConversationState.OPEN

    @property
    def speaks(self) -> list[str]:
        spoken = [code for p in self.participants.values() for code in p.speaks]
        return list(dict.fromkeys(spoken))

    @property
    def reads(self) -> set[str]:
        return set().union(*(p.reads for p in self.participants.values()))

    @property
    def channels(self) -> list[str]:
        return [p.channel for p in self.participants.values() if p.channel is not None]

    @property
    def wants_recording(self) -> bool:
        return any(p.recording for p in self.participants.values())

    def untranslated(self, reads: set[str]) -> list[str]:
        return sorted(reads - set(self.translation_workers))

    def wants_translation(self, spoken: str, into: str) -> bool:
        return any(into in p.targets_for(spoken) for p in self.participants.values())

    def add(self, participant: Participant) -> None:
        self._joined += 1
        participant.number = self._joined
        participant.can_speak = self.new_participants_can_speak
        self.participants[participant.id] = participant
        self.host_id = self.host_id or participant.id
        self.subscribe(participant.inbox, participant.reads)
        participant.inbox.put(JoinedConversation(self.id))
        self._publish_room()

    def remove(self, participant: Participant) -> list[Worker | None]:
        del self.participants[participant.id]
        if self.audio is not None and not self.participants:
            self.audio.discard()
        worker = self.close_channel(participant)
        self.unsubscribe(participant.inbox)
        participant.inbox.put(ShowWaitingLines())
        participant.inbox.end()
        self._publish_room()
        return [worker, *self.detach_unused_translation_workers()]

    def is_host(self, participant: Participant) -> bool:
        return self.host_id == participant.id

    def set_can_speak(self, participant: Participant, can_speak: bool) -> Worker | None:
        participant.can_speak = can_speak
        worker = None if can_speak else self.close_channel(participant)
        self._publish_room()
        return worker

    def set_everyone_can_speak(self, can_speak: bool) -> list[Worker | None]:
        self.new_participants_can_speak = can_speak
        workers = []
        for participant in self.participants.values():
            participant.can_speak = can_speak
            if not can_speak:
                workers.append(self.close_channel(participant))
        self._publish_room()
        return workers

    @property
    def room(self) -> RoomChanged:
        return RoomChanged.of(self.host_id, self.participants.values())

    def _publish_room(self) -> None:
        room = self.room
        for participant in self.participants.values():
            participant.inbox.put(room)

    def set_context(self, topic: str | None = None, glossary: list[str] | None = None) -> None:
        if topic is not None:
            self.topic = topic
        if glossary is not None:
            self.glossary = tuple(glossary)
        for worker in self.translation_workers.values():
            updater = getattr(worker, "update_context", None)
            if updater is not None:
                updater(topic=self.topic, glossary=self.glossary)

    def change_languages(
        self,
        participant: Participant,
        lang: str | None,
        target_lang: str | None,
        lang_map: object | None,
    ) -> None:
        if lang or target_lang or lang_map is not None:
            before = participant.reads
            participant.delivery.keep_languages()
            participant.set_languages(lang, target_lang, lang_map)
            for gone in before - participant.reads:
                if gone in self._translation_feeds:
                    self._translation_feeds[gone].unsubscribe(participant.inbox)
            self.subscribe(participant.inbox, participant.reads)
            participant.inbox.put(LanguagesChanged(participant.languages))
        participant.inbox.put(ConversationSettingsChanged())

    def open_channel(self, participant: Participant) -> None:
        participant.channel = participant.id
        self.audio.open_channel(participant.id)

    def push_audio(self, participant: Participant, pcm: bytes) -> None:
        if participant.channel is not None and self.audio is not None:
            participant.heard_at = clock.monotonic()
            self.audio.push(participant.channel, pcm)

    def hold(self, participant: Participant) -> None:
        """The transcription worker stays, so speakers keep their numbers."""
        participant.away = True
        self.end_line(participant)
        if participant.channel is not None and self.audio is not None:
            self.audio.close_channel(participant.channel)

    def welcome_back(self, participant: Participant) -> None:
        if not participant.away:
            self.end_line(participant)
            return
        participant.away = False
        if participant.channel is not None and self.audio is not None:
            self.audio.open_channel(participant.channel)

    def hand_over(self, host: Participant) -> bool:
        """The one who has been here longest becomes the host; False if nobody is here."""
        present = [p for p in self.participants.values() if p is not host and not p.away]
        if not present:
            return False
        self.host_id = min(present, key=lambda p: p.number).id
        return True

    def end_line(self, participant: Participant) -> None:
        """Silence finishes a line cut off halfway, unless someone else is being heard."""
        recently = clock.monotonic() - RECENTLY_HEARD_SEC
        others = (p for p in self.participants.values() if p is not participant)
        if participant.channel is None or self.audio is None:
            return
        if not any(p.channel is not None and p.heard_at > recently for p in others):
            self.audio.finish_line(participant.channel, LINE_END)

    def close_channel(self, participant: Participant) -> Worker | None:
        if participant.channel is None:
            return None
        if self.audio is not None:
            self.audio.close_channel(participant.channel)
        participant.channel = None
        if self.channels:
            return None
        worker, self.transcription_worker = self.transcription_worker, None
        self.finishing_worker = worker
        return worker

    def stamp(self, record: object, heard_from: float, heard_to: float) -> ConversationEvent | None:
        return self._timeline.stamp(record, heard_from, heard_to)

    def publish(self, event: ConversationEvent, lang: str | None = None) -> None:
        feed = self._feed if lang is None else self._translation_feeds.get(lang)
        if feed is not None:
            feed.publish(event)

    def subscribe(self, inbox: Inbox, langs: Iterable[str] = ()) -> Inbox:
        self._feed.subscribe(inbox)
        for lang in langs:
            self._translation_feeds.setdefault(lang, Feed()).subscribe(inbox)
        return inbox

    def unsubscribe(self, inbox: Inbox) -> None:
        self._feed.unsubscribe(inbox)
        for feed in self._translation_feeds.values():
            feed.unsubscribe(inbox)

    def detach_unused_translation_workers(self) -> list[Worker]:
        unused = sorted(set(self.translation_workers) - self.reads)
        for lang in unused:
            self._translation_feeds.pop(lang, None)
        return [self.translation_workers.pop(lang) for lang in unused]

    async def settle_translations(self) -> None:
        """Waits for the translations of what was said, but not for a translator that hangs."""
        settling = [asyncio.create_task(w.settle()) for w in self.translation_workers.values()]
        if settling:
            _, unsettled = await asyncio.wait(settling, timeout=SETTLE_SEC)
            for task in unsettled:
                task.cancel()

    def start_closing(self) -> list[Worker | None]:
        self.state = ConversationState.CLOSING
        for participant in self.participants.values():
            participant.channel = None
        workers = [self.transcription_worker, *self.translation_workers.values()]
        self.transcription_worker = None
        self.translation_workers.clear()
        return workers

    def dismiss(self, participant: Participant, error: Exception) -> None:
        participant.inbox.put(ShowWaitingLines())
        participant.inbox.put(Closed(error))

    def dismiss_participants(self, error: Exception | None) -> None:
        for participant in self.participants.values():
            if error is not None:
                self.dismiss(participant, error)
            participant.inbox.end()
        self.participants.clear()
