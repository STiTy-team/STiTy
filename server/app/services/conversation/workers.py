import asyncio
import time
from collections.abc import Callable, Iterable
from dataclasses import replace

from core.components.registry import Partial, Transcribed, Translated
from core.pipeline import Processor
from core.utils import logging, stream
from core.utils.audio import MultiChannelAudio

from app.models.conversation import Conversation, ConversationEvent, Inbox, Worker, is_partial
from app.models.sources import SourceLevels
from app.services.copilot import CopilotCollector
from app.services.echo import RoomEcho
from app.services.metrics import METRICS
from app.services.recording import RoomRecorder
from app.services.speech import RoomVoices

log = logging.getLogger(__name__)


class TranscriptionWorker:
    def __init__(
        self,
        conversation: Conversation,
        processor: Processor,
        on_fail: Callable[[], None],
        room_recorder: RoomRecorder | None = None,
        voices: RoomVoices | None = None,
        echo: RoomEcho | None = None,
    ):
        self._conversation = conversation
        self._audio = conversation.audio
        self._processor = processor
        self._on_fail = on_fail
        self._room_recorder = room_recorder
        self._voices = voices
        self._echo = echo
        self._partial_seq = 0
        self._levels: SourceLevels | None = SourceLevels()
        self._task = asyncio.create_task(self._run(), name=f"transcription:{conversation.id}")

    async def close(self) -> None:
        self._audio.end()
        await self._task

    async def _run(self) -> None:
        conversation_id = self._conversation.id
        stream.bind(conversation=conversation_id, worker="transcription")
        stream.start_clock()
        languages = self._conversation.speaks
        self._processor.start(languages=languages)
        log.info(
            "Started transcription worker for conversation %s (languages: %s)",
            conversation_id,
            languages or "any",
        )
        try:
            async for chunk in self._audio.chunks():
                stream.audio_position(chunk.start)
                self._observe(chunk)
                started = time.perf_counter()
                records = await self._processor.process(chunk)
                METRICS.observe_ms("asr_chunk", (time.perf_counter() - started) * 1000.0)
                await self._publish(records, chunk.start)
            await self._publish(await self._processor.finish(), self._audio.seconds)
        except Exception:
            log.exception("Transcription worker failed for conversation %s", conversation_id)
            self._audio.end()
            self._on_fail()
        finally:
            if self._room_recorder is not None:
                self._room_recorder.close()
            await self._processor.close()
            log.info("Stopped transcription worker for conversation %s", conversation_id)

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
        for record in records:
            event = self._conversation.stamp(record, heard_from, self._audio.seconds)
            if event is None:
                continue
            if isinstance(record, Transcribed):
                event = replace(event, sources=self._take_sources())
                if self._echo is not None and await self._echo.drops(event):
                    cleared = Partial(text="", language="", seq=self._partial_seq)
                    self._conversation.publish(replace(event, record=cleared, dropped=True))
                    continue
            elif isinstance(record, Partial):
                self._partial_seq = record.seq
            self._conversation.publish(event)
            published.append(event)
        if self._echo is not None and any(isinstance(r, Transcribed) for r in records):
            self._echo.end_lines(self._audio.seconds)
        if self._voices is not None:
            self._voices.learn(published)


class TranslationWorker:
    def __init__(
        self,
        conversation: Conversation,
        lang: str,
        processor: Processor,
        copilot: CopilotCollector | None = None,
    ):
        self._conversation = conversation
        self._copilot = copilot
        self._lang = lang
        self._processor = processor
        self._inbox = conversation.subscribe(Inbox(droppable=is_partial))
        self._idle = asyncio.Event()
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

    async def settle(self) -> None:
        while len(self._inbox) and not self._task.done():
            await asyncio.sleep(0)
        await self._idle.wait()

    async def close(self) -> None:
        self._conversation.unsubscribe(self._inbox)
        self._inbox.end()
        await self._task

    async def _run(self) -> None:
        conversation_id, lang = self._conversation.id, self._lang
        stream.bind(conversation=conversation_id, worker="translation", lang=lang)
        stream.start_clock()
        self._processor.start(languages=self._conversation.speaks, target_lang=lang)
        self.update_context(topic=self._conversation.topic, glossary=self._conversation.glossary)
        log.info("Started %s translation worker for conversation %s", lang, conversation_id)
        try:
            while (event := await self._next()) is not None:
                await self._translate(event)
        except Exception:
            log.exception("%s translation worker failed for conversation %s", lang, conversation_id)
        finally:
            self._idle.set()
            await self._processor.close()
            log.info("Stopped %s translation worker for conversation %s", lang, conversation_id)

    async def _next(self) -> ConversationEvent | None:
        if not len(self._inbox):
            self._idle.set()
        event = await self._inbox.get()
        self._idle.clear()
        return event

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
        if not self._processor.accepts(record):
            return
        if self._is_outdated(event):
            METRICS.inc("stity_outdated_drafts_skipped_total")
            return
        if not self._conversation.wants_translation(record.language, into=self._lang):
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
                lambda later: is_partial(later)
                and later.segment.number == event.segment.number
            )
        )

    def _is_dropped(self, event: ConversationEvent) -> bool:
        echo = self._conversation.echo
        return echo is not None and echo.is_dropped(event)

    async def _must_wait(self, event: ConversationEvent, output: object) -> bool:
        echo = self._conversation.echo
        if (
            echo is None
            or not isinstance(event.record, Partial)
            or not isinstance(output, Translated)
            or not output.translation.strip()
        ):
            return False
        return bool(self._held) or await echo.hears_us(event)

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
    for worker in workers:
        if worker is not None:
            await worker.close()
