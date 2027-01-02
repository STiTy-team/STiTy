import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import replace
from enum import StrEnum

from core.components.overlap.separator import is_novel_overlap_text
from core.components.registry import Partial, Transcribed, Translated
from core.components.translation import usage
from core.pipeline import Processor, stages
from core.utils import clock, logging, stream
from core.utils.audio import MultiChannelAudio

from app.models.conversation import (
    Conversation,
    ConversationEvent,
    Inbox,
    TranslationLate,
    Worker,
    is_partial,
)
from app.models.sources import SourceLevels
from app.services.copilot import CopilotCollector
from app.services.echo import RoomEcho
from app.services.metrics import METRICS
from app.services.recording import RoomRecorder
from app.services.speech import RoomVoices, SpeechService

log = logging.getLogger(__name__)

RECOGNIZER_STALL_SEC = 3.0
RECOGNIZER_BEHIND_SEC = 2.0
RECOGNIZER_RETRY_SEC = 1.0
RECOGNIZER_GIVE_UP_SEC = 60.0
FINISHING_WORKER_SEC = 2.0
TRANSLATION_LATE_SEC = 2.5
TRANSLATION_CLOSE_SEC = 2.0
LAST_CHANCE_SEC = 0.2
MAX_WAITING_LINES = 32
MAX_FAILURES_IN_A_ROW = 5
PAUSE_AFTER_FAILURES_SEC = 30.0

_still_closing: set[asyncio.Task] = set()


class WorkerState(StrEnum):
    OK = "ok"
    BEHIND = "behind"
    STALLED = "stalled"
    PAUSED = "paused"


ECHO_HOLD_LIMIT_SEC = 1.5
ECHO_RECENT_WINDOW_SEC = 2.0


def _close_later(task: asyncio.Task) -> None:
    _still_closing.add(task)
    task.add_done_callback(_still_closing.discard)


class TranscriptionWorker:
    def __init__(
        self,
        conversation: Conversation,
        processor: Processor,
        on_fail: Callable[[], None],
        room_recorder: RoomRecorder | None = None,
        voices: RoomVoices | None = None,
        echo: RoomEcho | None = None,
        after: "TranscriptionWorker | None" = None,
    ):
        self._after = after
        self._conversation = conversation
        self._audio = conversation.audio
        self._processor = processor
        self._on_fail = on_fail
        self._room_recorder = room_recorder
        self._voices = voices
        self._echo = echo
        self._partial_seq = 0
        self._recent_kept: deque[str] = deque(maxlen=12)
        self._levels: SourceLevels | None = SourceLevels()
        self._chunks_heard = 0
        self._hearing_since: float | None = None
        self._failing_since: float | None = None
        self._audio.on_drop = self._count_dropped
        self._audio.is_heard_elsewhere = self._is_heard_elsewhere
        self._dropped_sec = 0.0
        self._task = asyncio.create_task(self._run(), name=f"transcription:{conversation.id}")

    @property
    def seconds_behind(self) -> float:
        return self._audio.waiting_seconds + self._hearing_for()

    @property
    def state(self) -> WorkerState:
        if self._hearing_for() > RECOGNIZER_STALL_SEC:
            return WorkerState.STALLED
        behind = self.seconds_behind > RECOGNIZER_BEHIND_SEC
        return WorkerState.BEHIND if behind else WorkerState.OK

    async def close(self) -> None:
        """Hears what is waiting to its end, unless the recognizer stopped answering."""
        self._audio.end()
        heard = -1
        while not self._task.done() and heard != self._chunks_heard:
            heard = self._chunks_heard
            await asyncio.wait({self._task}, timeout=RECOGNIZER_STALL_SEC)
        if not self._task.done():
            log.warning("Gave up on the recognizer of conversation %s", self._conversation.id)
            self._task.cancel()
            _close_later(self._task)

    def _hearing_for(self) -> float:
        since = self._hearing_since
        return 0.0 if since is None else clock.elapsed_since(since)

    def _is_heard_elsewhere(self, channel: str, others: set[str]) -> bool:
        mixer = self._processor.parts.get("mixer")
        return mixer is not None and mixer.hears_same_room(channel, others)

    def _count_dropped(self, seconds: float) -> None:
        METRICS.inc("stity_audio_dropped_ms_total", round(seconds * 1000))
        if not self._dropped_sec:
            log.warning("Dropping audio of conversation %s: too much waits", self._conversation.id)
        self._dropped_sec += seconds

    async def _run(self) -> None:
        conversation_id = self._conversation.id
        stream.bind(conversation=conversation_id, worker="transcription")
        stream.start_clock()
        languages = self._conversation.speaks
        try:
            self._processor.start(languages=languages)
            log.info(
                "Started transcription worker for conversation %s (languages: %s)",
                conversation_id,
                languages or "any",
            )
            await self._let_the_one_before_finish()
            async for chunk in self._audio.chunks():
                stream.audio_position(chunk.start)
                self._observe(chunk)
                if self._conversation.speaks != languages:
                    languages = self._conversation.speaks
                    self._processor.set_languages(languages)
                    log.info("Conversation %s now speaks %s", conversation_id, languages or "any")
                started = time.perf_counter()
                self._hearing_since = clock.monotonic()
                records = await self._hear(chunk)
                self._hearing_since = None
                self._chunks_heard += 1
                METRICS.observe_ms("asr_chunk", (time.perf_counter() - started) * 1000.0)
                await self._publish(records, chunk.start)
            self._hearing_since = clock.monotonic()
            await self._publish(await self._finish(), self._audio.seconds)
        except Exception:
            log.exception("Transcription worker failed for conversation %s", conversation_id)
            self._audio.end()
            self._on_fail()
        finally:
            self._hearing_since = None
            if self._room_recorder is not None:
                self._room_recorder.close()
            await self._processor.close()
            log.info("Stopped transcription worker for conversation %s", conversation_id)

    async def _let_the_one_before_finish(self) -> None:
        """Its last lines were said first, so they have to come first."""
        before, self._after = self._after, None
        if before is not None:
            await asyncio.wait({before._task}, timeout=FINISHING_WORKER_SEC)

    async def _hear(self, chunk: MultiChannelAudio) -> list:
        """One failure loses at most this chunk; a recognizer that stays broken ends the room."""
        try:
            records = await self._processor.process(chunk)
        except Exception:
            self._failing_since = self._failing_since or clock.monotonic()
            if clock.elapsed_since(self._failing_since) >= RECOGNIZER_GIVE_UP_SEC:
                raise
            METRICS.inc("stity_recognizer_failures_total")
            log.exception("Recognizer failed in conversation %s", self._conversation.id)
            await asyncio.sleep(RECOGNIZER_RETRY_SEC)
            return []
        self._failing_since = None
        return records

    async def _finish(self) -> list:
        """A recognizer that fails here is asked once more: it can still give the words it has."""
        try:
            return await self._processor.finish()
        except Exception:
            METRICS.inc("stity_recognizer_failures_total")
            log.exception("Recognizer failed at the end of conversation %s", self._conversation.id)
        await asyncio.sleep(RECOGNIZER_RETRY_SEC)
        try:
            return await self._processor.finish()
        except Exception:
            log.exception("The last words of conversation %s are lost", self._conversation.id)
            return []

    def _observe(self, chunk: MultiChannelAudio) -> None:
        """What's kept about each client is optional: a failure here never reaches transcription."""
        if self._levels is not None:
            try:
                self._levels.add(chunk)
            except Exception:
                log.exception("Stopped tracking source levels")
                self._levels = None
        if self._room_recorder is not None:
            self._room_recorder.write(chunk)
        if self._voices is not None:
            self._voices.hear(chunk)
        if self._echo is not None:
            self._echo.hear(chunk)

    def _take_sources(self) -> tuple:
        if self._levels is None:
            return ()
        try:
            return self._levels.take()
        except Exception:
            log.exception("Stopped tracking source levels")
            self._levels = None
            return ()

    async def _publish(self, records: list, heard_from: float) -> None:
        published = []
        batch_overlaps = [
            r.original for r in records if isinstance(r, Transcribed) and r.commit_reason == "overlap"
        ]
        for record in records:
            event = self._conversation.stamp(record, heard_from, self._audio.seconds)
            if event is None:
                continue
            if isinstance(record, Transcribed):
                event = replace(event, sources=self._take_sources())
                if self._echo is not None:
                    if self._echo.recovers_bargein and hasattr(self._processor, "recover_echo_bargein"):
                        check = await self._echo.inspect(event)
                        if check is not None:
                            if self._echo.wants_bargein_recovery(check, record):
                                recovered = await self._processor.recover_echo_bargein(
                                    check.mic_audio, check.ref_audios, check.spoken_text
                                )
                                pure_echo = (
                                    recovered is not None and recovered.commit_reason == "pure_echo"
                                )
                                if pure_echo:
                                    recovered = None
                                known = " ".join(list(self._recent_kept) + batch_overlaps).strip()
                                novel = recovered is not None and bool(recovered.original) and (
                                    not known
                                    or is_novel_overlap_text(
                                        recovered.original,
                                        known,
                                        candidate_lang=recovered.language,
                                        primary_lang=record.language,
                                    )
                                )
                                if check.decision.is_echo:
                                    if novel and recovered is not None:
                                        record = recovered
                                        event = replace(event, record=record)
                                        METRICS.inc("stity_echo_bargein_recovered_total")
                                    else:
                                        self._echo.record_decision(event, check.decision)
                                        cleared = Partial(text="", language="", seq=self._partial_seq)
                                        self._conversation.publish(
                                            replace(event, record=cleared, dropped=True)
                                        )
                                        continue
                                elif (
                                    pure_echo
                                    and check.decision.covered >= 0.70
                                    and record.confidence is not None
                                    and record.confidence < -0.20
                                ):
                                    self._echo.record_decision(
                                        event, replace(check.decision, is_echo=True, reason="echo")
                                    )
                                    cleared = Partial(text="", language="", seq=self._partial_seq)
                                    self._conversation.publish(
                                        replace(event, record=cleared, dropped=True)
                                    )
                                    continue
                                elif novel and recovered is not None and (
                                    record.confidence is None
                                    or (recovered.confidence or -1.0) > record.confidence
                                ):
                                    record = recovered
                                    event = replace(event, record=record)
                                    METRICS.inc("stity_echo_bargein_recovered_total")
                                else:
                                    self._echo.record_decision(event, check.decision)
                            elif self._echo.record_decision(event, check.decision):
                                cleared = Partial(text="", language="", seq=self._partial_seq)
                                self._conversation.publish(
                                    replace(event, record=cleared, dropped=True)
                                )
                                continue
                    elif await self._echo.drops(event):
                        cleared = Partial(text="", language="", seq=self._partial_seq)
                        self._conversation.publish(replace(event, record=cleared, dropped=True))
                        continue
                if record.original:
                    self._recent_kept.append(record.original)
            elif isinstance(record, Partial):
                self._partial_seq = record.seq
            self._conversation.publish(event)
            published.append(event)
        if self._echo is not None and any(isinstance(r, Transcribed) for r in records):
            self._echo.end_lines(self._audio.seconds)
        if self._voices is not None:
            self._voices.learn(published)


class LineInbox(Inbox[ConversationEvent]):
    """What a translator still has to do. Past `MAX_WAITING_LINES` it sheds its oldest line."""

    def __init__(
        self,
        on_put: Callable[[ConversationEvent], None],
        on_shed: Callable[[ConversationEvent], None],
    ):
        super().__init__(droppable=is_partial)
        self._on_put = on_put
        self._on_shed = on_shed
        self.idle = asyncio.Event()

    def put(self, item: ConversationEvent) -> None:
        if self._ended:
            return
        self.idle.clear()
        if not is_partial(item):
            lines = [old for old in self._items if not is_partial(old)]
            if len(lines) >= MAX_WAITING_LINES:
                oldest = lines[0].segment.number
                self._items = deque(i for i in self._items if i.segment.number > oldest)
                self._on_shed(lines[0])
        super().put(item)
        self._on_put(item)


class WaitingLines:
    """The lines a translator owes, and since when; `on_late` hears of each that takes long."""

    def __init__(self, on_late: Callable[[ConversationEvent], None]):
        self._on_late = on_late
        self._lines: dict[int, tuple[float, asyncio.TimerHandle]] = {}

    def __len__(self) -> int:
        return len(self._lines)

    def __contains__(self, event: ConversationEvent) -> bool:
        return event.segment.number in self._lines

    @property
    def seconds(self) -> float:
        return max((clock.elapsed_since(since) for since, _ in self._lines.values()), default=0.0)

    def add(self, event: ConversationEvent) -> None:
        timer = asyncio.get_running_loop().call_later(TRANSLATION_LATE_SEC, self._on_late, event)
        self._lines[event.segment.number] = (clock.monotonic(), timer)

    def remove(self, event: ConversationEvent) -> None:
        _, timer = self._lines.pop(event.segment.number, (0.0, None))
        if timer is not None:
            timer.cancel()

    def clear(self) -> None:
        for _, timer in self._lines.values():
            timer.cancel()
        self._lines.clear()


class TranslationWorker:
    """Translates a room into one language, and never leaves a line without an answer.

    A line that cannot be translated is published untranslated: when too many wait, when the
    processor fails on it, or while it rests after failing several times in a row.
    """

    def __init__(
        self,
        conversation: Conversation,
        lang: str,
        processor: Processor,
        copilot: CopilotCollector | None = None,
        speech: SpeechService | None = None,
    ):
        self._conversation = conversation
        self._copilot = copilot
        self._speech = speech
        self._lang = lang
        self._processor = processor
        self._inbox = LineInbox(on_put=self._expect, on_shed=self._shed)
        self._waiting = WaitingLines(on_late=self._announce_late)
        self._unseen: deque[ConversationEvent] = deque(maxlen=MAX_WAITING_LINES)
        self._started = False
        self._speaks: list[str] = []
        self._failures = 0
        self._paused_until: float | None = None
        self._drained = False
        conversation.subscribe(self._inbox)
        self._held: list[tuple[ConversationEvent, Translated]] = []
        self._task = asyncio.create_task(self._run(), name=f"translation:{conversation.id}:{lang}")

    @property
    def degraded(self) -> bool:
        translator = getattr(self._processor, "parts", {}).get("translation")
        return bool(getattr(translator, "degraded", False))

    @property
    def fallback_calls(self) -> int:
        translator = getattr(self._processor, "parts", {}).get("translation")
        return int(getattr(translator, "fallback_calls", 0) or 0)

    def update_context(self, *, topic: str | None, glossary: tuple[str, ...] | None) -> None:
        translator = getattr(self._processor, "parts", {}).get("translation")
        setter = getattr(translator, "set_context", None)
        if setter is not None:
            setter(topic=topic, glossary=glossary)
        forget = getattr(self._processor, "forget_draft", None)
        if forget is not None:
            forget()

    @property
    def lines_waiting(self) -> int:
        return len(self._waiting)

    @property
    def seconds_behind(self) -> float:
        return self._waiting.seconds

    @property
    def state(self) -> WorkerState:
        if self._paused_until is not None:
            return WorkerState.PAUSED
        behind = self.seconds_behind > TRANSLATION_LATE_SEC
        return WorkerState.BEHIND if behind else WorkerState.OK

    async def settle(self) -> None:
        await self._inbox.idle.wait()

    async def close(self) -> None:
        """Every line gets `TRANSLATION_CLOSE_SEC` from when it was said, not from now."""
        self._conversation.unsubscribe(self._inbox)
        self._inbox.end()
        left = max(LAST_CHANCE_SEC, TRANSLATION_CLOSE_SEC - self.seconds_behind)
        await asyncio.wait({self._task}, timeout=left)
        if not self._task.done():
            if not self._drained:
                self._task.cancel()
            _close_later(self._task)

    async def _run(self) -> None:
        conversation_id, lang = self._conversation.id, self._lang
        stream.bind(conversation=conversation_id, worker="translation", lang=lang)
        stream.start_clock()
        log.info("Started %s translation worker for conversation %s", lang, conversation_id)
        try:
            while (event := await self._next()) is not None:
                await self._answer(event)
        finally:
            self._drained = True
            self._inbox.idle.set()
            self._waiting.clear()
            await self._processor.close()
            log.info("Stopped %s translation worker for conversation %s", lang, conversation_id)

    async def _next(self) -> ConversationEvent | None:
        if not len(self._inbox):
            self._inbox.idle.set()
        return await self._inbox.get()

    async def _answer(self, event: ConversationEvent) -> None:
        if self._is_paused():
            self._publish_untranslated(event)
            return
        try:
            self._start_processor()
            self._catch_up()
            await self._translate(event)
            if isinstance(event.record, Transcribed):
                self._failures = 0
        except Exception:
            self._fail()
            self._publish_untranslated(event)
        finally:
            if isinstance(event.record, Transcribed):
                self._waiting.remove(event)

    def _start_processor(self) -> None:
        speaks = self._conversation.speaks
        if self._started:
            if speaks != self._speaks:
                self._speaks = speaks
                self._processor.set_languages(speaks)
            return
        self._speaks = speaks
        self._processor.start(languages=speaks, target_lang=self._lang)
        self.update_context(topic=self._conversation.topic, glossary=self._conversation.glossary)
        self._started = True

    def _fail(self) -> None:
        METRICS.inc("stity_translation_failures_total")
        self._started = False
        self._held.clear()
        self._failures += 1
        log.exception("%s translation failed in conversation %s", self._lang, self._conversation.id)
        if self._failures >= MAX_FAILURES_IN_A_ROW:
            self._paused_until = clock.monotonic() + PAUSE_AFTER_FAILURES_SEC
            log.error("Paused %s translation for %.0fs", self._lang, PAUSE_AFTER_FAILURES_SEC)

    def _is_paused(self) -> bool:
        if self._paused_until is not None and clock.monotonic() >= self._paused_until:
            self._paused_until = None
        return self._paused_until is not None

    def _shed(self, event: ConversationEvent) -> None:
        self._unseen.append(event)
        if isinstance(event.record, Transcribed):
            METRICS.inc("stity_translations_shed_total")
            self._publish_untranslated(event)
            self._waiting.remove(event)

    def _catch_up(self) -> None:
        while self._unseen:
            event = self._unseen.popleft()
            if event.dropped:
                self._forget_line()
                continue
            self._held.clear()
            if self._processor.accepts(event.record):
                self._processor.skip(event.record)

    def _expect(self, event: ConversationEvent) -> None:
        self._processor.overtake(event.record)
        if isinstance(event.record, Transcribed) and self._is_wanted(event):
            self._waiting.add(event)

    def _is_wanted(self, event: ConversationEvent) -> bool:
        """A line wanted when it was said stays wanted, whatever languages are chosen after it."""
        return event in self._waiting or self._conversation.wants_translation(
            event.record.language, into=self._lang
        )

    def _announce_late(self, event: ConversationEvent) -> None:
        METRICS.inc("stity_translations_late_total")
        self._conversation.publish(replace(event, record=TranslationLate(self._lang)), self._lang)

    def _publish_untranslated(self, event: ConversationEvent) -> None:
        if not isinstance(event.record, Transcribed) or self._is_dropped(event):
            return
        if not self._is_wanted(event):
            self._note(event)
            return
        published = replace(event, record=stages.untranslated(event.record, self._lang))
        self._conversation.publish(published, self._lang)
        self._note(published)

    async def _translate(self, event: ConversationEvent) -> None:
        record = event.record
        if event.dropped:
            self._forget_line()
            return
        if self._is_dropped(event):
            return
        if isinstance(record, Transcribed):
            self._release_held()
        elif isinstance(record, Partial) and not record.text.strip():
            self._held.clear()
        elif isinstance(record, Partial) and self._held:
            await self._maybe_release_held(event)
        if not self._processor.accepts(record):
            return
        if self._is_outdated(event):
            METRICS.inc("stity_outdated_drafts_skipped_total")
            return
        if not self._is_wanted(event):
            self._processor.skip(record)
            self._note(event)
            return
        set_emitter = getattr(self._processor, "set_emitter", None)
        if set_emitter is not None:
            set_emitter(lambda output: self._publish(event, output))
        started = time.perf_counter()
        try:
            outputs = await self._processor.process(record)
        finally:
            if set_emitter is not None:
                set_emitter(None)
        if isinstance(record, Transcribed):
            METRICS.observe_ms("mt_final", (time.perf_counter() - started) * 1000.0)
        for output in outputs:
            if await self._must_wait(event, output):
                METRICS.inc("stity_echo_early_held_total")
                self._held.append((event, output))
            else:
                self._publish(event, output)

    def _is_outdated(self, event: ConversationEvent) -> bool:
        return (
            is_partial(event)
            and bool(event.record.text.strip())
            and self._inbox.holds(
                lambda later: later.segment.number == event.segment.number
            )
        )

    def _is_dropped(self, event: ConversationEvent) -> bool:
        echo = self._conversation.echo
        return echo is not None and echo.is_dropped(event)

    async def _maybe_release_held(self, event: ConversationEvent) -> None:
        echo = self._conversation.echo
        if echo is None or not self._held:
            return
        audible_until = float(getattr(echo, "audible_until", 0.0) or 0.0)
        past_limit = event.ended_at >= audible_until + ECHO_HOLD_LIMIT_SEC
        if past_limit:
            recent_check = getattr(echo, "hears_us_recently", None)
            still_echo = (
                await recent_check(event, ECHO_RECENT_WINDOW_SEC)
                if recent_check is not None
                else await echo.hears_us(event)
            )
            if not still_echo:
                METRICS.inc("stity_echo_hold_released_total")
                self._release_held()

    async def _must_wait(self, event: ConversationEvent, output: object) -> bool:
        echo = self._conversation.echo
        if (
            echo is None
            or not isinstance(event.record, Partial)
            or not isinstance(output, Translated)
            or not output.translation.strip()
        ):
            return False
        if self._held:
            return True
        return await echo.hears_us(event)

    def _publish(self, event: ConversationEvent, output: object) -> None:
        if self._is_dropped(event):
            return
        if self._held and isinstance(output, Partial):
            output = self._without_held(output)
        published = replace(event, record=output)
        self._conversation.publish(published, self._lang)
        if isinstance(output, Translated):
            self._count(output)
            self._note(published)
            self._prewarm_speech(output)

    def _prewarm_speech(self, output: Translated) -> None:
        if (
            self._speech is None
            or output.unclear
            or not output.translation.strip()
            or len(self._conversation.participants) != 1
        ):
            return
        participant_id = next(iter(self._conversation.participants))
        if not self._speech.wants_prewarm(participant_id):
            return
        voices = self._conversation.voices
        voice = voices.key(output.speaker) if voices is not None and output.speaker else ""
        self._speech.prewarm(
            text=output.translation,
            language=self._lang,
            rate=1.15,
            voice=voice,
            unfinished=not output.original.strip(),
        )

    def _without_held(self, partial: Partial) -> Partial:
        held = " ".join(piece.translation for _, piece in self._held)
        return replace(
            partial,
            committed_translation=partial.committed_translation.removesuffix(held).rstrip(),
            translation=f"{held} {partial.translation}".strip(),
        )

    def _release_held(self) -> None:
        held, self._held = self._held, []
        for event, piece in held:
            self._publish(event, piece)

    def _forget_line(self) -> None:
        self._held.clear()
        self._processor.forget_line()
        if self._copilot is not None:
            self._copilot.forget_line(self._lang)

    def _count(self, output: Translated) -> None:
        if not output.original.strip():
            METRICS.inc("stity_spoken_early_total")
        elif output.unclear:
            METRICS.inc("stity_unclear_turns_total")

    def _note(self, event: ConversationEvent) -> None:
        if self._copilot is None:
            return
        try:
            self._copilot.observe(event, self._lang)
        except Exception:
            log.exception("Stopped taking notes for conversation %s", self._conversation.id)
            self._copilot = None


async def close_workers(workers: Iterable[Worker | None]) -> None:
    """Transcription first: its last lines still get translated."""
    open_workers = [worker for worker in workers if worker is not None]
    for worker in open_workers:
        if isinstance(worker, TranscriptionWorker):
            await worker.close()
    await asyncio.gather(
        *(w.close() for w in open_workers if not isinstance(w, TranscriptionWorker))
    )


async def finish_within(seconds: float, closings: Iterable[Awaitable[None]]) -> None:
    """Runs `closings` and waits for every worker still closing, then leaves the rest behind."""
    ends_at = clock.monotonic() + seconds
    tasks = {asyncio.ensure_future(closing) for closing in closings} | _still_closing
    while tasks and (left := ends_at - clock.monotonic()) > 0:
        _, tasks = await asyncio.wait(tasks, timeout=left)
        tasks = tasks | _still_closing
    for task in tasks:
        task.cancel()
    if tasks:
        log.warning("Left %d closing task(s) behind", len(tasks))


def worker_health(conversations: Iterable[Conversation]) -> dict:
    rooms = list(conversations)
    hearing = [
        worker
        for c in rooms
        if isinstance(worker := c.transcription_worker, TranscriptionWorker)
    ]
    translating = [
        worker
        for c in rooms
        for worker in c.translation_workers.values()
        if isinstance(worker, TranslationWorker)
    ]

    def worst(workers: list, *states: WorkerState) -> str:
        found = {worker.state for worker in workers}
        return next((state for state in states if state in found), WorkerState.OK)

    return {
        "recognizer": worst(hearing, WorkerState.STALLED, WorkerState.BEHIND),
        "recognizers_stalled": sum(w.state == WorkerState.STALLED for w in hearing),
        "audio_behind_sec": round(max((w.seconds_behind for w in hearing), default=0.0), 1),
        "translation": worst(translating, WorkerState.PAUSED, WorkerState.BEHIND),
        "translators_paused": sum(w.state == WorkerState.PAUSED for w in translating),
        "translation_behind_sec": round(max((w.seconds_behind for w in translating), default=0.0), 1),
        "lines_waiting": sum(w.lines_waiting for w in translating),
        **usage.status(),
    }
