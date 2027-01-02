import asyncio
import dataclasses
from collections import deque
from collections.abc import Callable
from contextvars import Context, copy_context

from core.components.correction import correctors
from core.components.mixer import mixers
from core.components.registry import Draft, Partial, Transcribed, Translated
from core.components.translation.base import TranslationFailed
from core.pipeline import stages
from core.components.transcription import transcribers
from core.components.translation import translators
from core.components.vad import detectors
from core.errors import ConfigError
from core.utils import langs, logging, timing
from core.utils.audio import SAMPLING_RATE

from . import pipelines, stages
from .base import Pipeline, Processor, RunsPer, Stage
from .cascade import SpeechProcessor
from .revising_processor import DEFAULTS, RevisingTranslationProcessor

log = logging.getLogger(__name__)

WITHOUT_EFFECT = frozenset({"async_commit", "async_revise", "fast_harvest"})


@dataclasses.dataclass(frozen=True)
class Heard:
    record: Partial | Transcribed
    line: int
    audio_sec: float
    elapsed_sec: float
    context: Context


class TranslationLane:
    """Translates into one language beside the listening, as the server's `TranslationWorker` does.

    One record at a time and in order; open words are left out when newer words of the same
    line, or the finished line, already wait.
    """

    def __init__(self, processor: Processor, wants: Callable[[str], bool], made: list):
        self._processor = processor
        self._wants = wants
        self._made = made
        self._waiting: deque[Heard] = deque()
        self._task: asyncio.Task | None = None

    def put(self, heard: Heard) -> None:
        self._waiting.append(heard)
        self._processor.overtake(heard.record)
        if self._task is None:
            self._task = asyncio.create_task(self._work())

    def raise_failure(self) -> None:
        if self._task is not None and self._task.done():
            self._task.result()

    async def finish(self) -> None:
        while self._task is not None:
            await self._task

    def cancel(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()

    async def _work(self) -> None:
        while self._waiting:
            heard = self._waiting.popleft()
            if not self._is_outdated(heard):
                await asyncio.create_task(self._answer(heard), context=heard.context)
        self._task = None

    def _is_outdated(self, heard: Heard) -> bool:
        return (
            isinstance(heard.record, Partial)
            and bool(heard.record.text.strip())
            and any(x.line == heard.line for x in self._waiting)
        )

    async def _answer(self, heard: Heard) -> None:
        if not self._wants(heard.record.language):
            self._processor.skip(heard.record)
            return
        self._processor.set_emitter(lambda output: self._keep(heard, output))
        try:
            outputs = await self._processor.process(heard.record)
        except TranslationFailed:
            outputs = (
                [stages.untranslated(heard.record, self._processor.target_lang)]
                if isinstance(heard.record, Transcribed)
                else []
            )
        finally:
            self._processor.set_emitter(None)
        for output in outputs:
            self._keep(heard, output)

    def _keep(self, heard: Heard, output: Partial | Translated) -> None:
        times = {
            "decision_audio_sec": heard.audio_sec,
            "committed_elapsed_sec": heard.elapsed_sec,
            "translated_elapsed_sec": timing.elapsed(),
        }
        if isinstance(output, Translated):
            if output.original:
                del times["decision_audio_sec"], times["committed_elapsed_sec"]
            if output.translation:
                output = dataclasses.replace(output, **times)
            self._made.append(output)
        elif output.translation:
            self._made.append(
                Draft(
                    text=output.text,
                    translation=output.translation,
                    committed_translation=output.committed_translation,
                    language=output.language,
                    target_lang=output.target_lang,
                    **times,
                )
            )


@pipelines.register("cascade:revise")
class RevisingCascadePipeline(Pipeline):
    REQUIRED = (transcribers,)
    OPTIONAL = (mixers, detectors, correctors, translators)
    STAGES = (
        Stage(
            parts=("mixer", "vad", "transcription"),
            runs_per=RunsPer.ROOM,
            processor=SpeechProcessor,
        ),
        Stage(
            parts=("correction", "translation"),
            runs_per=RunsPer.TARGET_LANG,
            processor=RevisingTranslationProcessor,
        ),
    )
    SETTINGS = {
        "agree_k": int,
        "mask_k": int,
        "min_src_words": int,
        "src_step_words": int,
        "min_emit_words": int,
        "clause_snap": bool,
        "force_prefix": bool,
        "tail_mask": bool,
        "max_wait_words": int,
        "draft_pending": bool,
        "head_start": bool,
        "sentence_slot": bool,
        "early_speak": bool,
        "clause_emit": bool,
        "clause_min_words": int,
        "guard_ko_numbers": bool,
        "min_confidence": float,
        "newcomer_confidence": float,
        "unclear_confidence": float,
        "translate_mixed": bool,
        "context_with_translations": bool,
        "context_with_speakers": bool,
        "stream_drafts": bool,
        "number_check": bool,
    }

    _lanes: tuple[TranslationLane, ...] = ()

    @classmethod
    def validate(cls, leftover_options: dict) -> dict:
        unknown = sorted(set(leftover_options) - set(cls.SETTINGS) - WITHOUT_EFFECT)
        if unknown:
            raise ConfigError(
                f"pipeline: {cls.NAME!r} has no setting(s) {unknown} "
                f"(it accepts: {sorted(cls.SETTINGS)})"
            )
        ignored = sorted(WITHOUT_EFFECT & set(leftover_options))
        if ignored:
            log.warning(
                "[PIPELINE] %s: no effect, translation always runs beside the listening. "
                "Runs made when they had one are not comparable in delay.",
                ", ".join(ignored),
            )
        return DEFAULTS | {
            key: read(leftover_options[key])
            for key, read in cls.SETTINGS.items()
            if leftover_options.get(key) is not None
        }

    def start(self, *, languages: list[str], target_lang: str, own_lang: str | None = None) -> None:
        self._cancel()
        self._made: list = []
        self._line = 0
        self._heard_samples = 0
        hearing, translating = self.STAGES
        self._hearing = self._parts_of(hearing)
        stages.start(self._hearing, languages=languages)
        lanes = []
        for lang in dict.fromkeys(code for code in (target_lang, own_lang) if code):
            processor = translating.processor(self._parts_of(translating), settings=self.settings)
            processor.start(languages=languages, target_lang=lang)
            lanes.append(
                TranslationLane(
                    processor,
                    lambda spoken, into=lang: into
                    == langs.pick_target(spoken, lang=own_lang or "", target_lang=target_lang),
                    self._made,
                )
            )
        self._lanes = tuple(lanes)

    async def close(self) -> None:
        self._cancel()
        await super().close()

    async def listen(self, audio: bytes) -> list:
        self._heard_samples += len(audio) // 2
        self._pass_on(await stages.hear(self._hearing, audio))
        for lane in self._lanes:
            lane.raise_failure()
        return self._take_made()

    async def finish(self) -> list:
        self._pass_on(await stages.finish(self._hearing))
        for lane in self._lanes:
            await lane.finish()
        return self._take_made()

    def _parts_of(self, stage: Stage) -> dict:
        return {kind: self.parts[kind] for kind in stage.parts if kind in self.parts}

    def _cancel(self) -> None:
        for lane in self._lanes:
            lane.cancel()

    def _pass_on(self, records: list) -> None:
        audio_sec = round(self._heard_samples / SAMPLING_RATE, 3)
        for record in records:
            self._made.append(record)
            if not isinstance(record, (Partial, Transcribed)):
                continue
            heard = Heard(record, self._line, audio_sec, timing.elapsed() or 0.0, copy_context())
            for lane in self._lanes:
                lane.put(heard)
            if isinstance(record, Transcribed):
                self._line += 1

    def _take_made(self) -> list:
        made = self._made[:]
        self._made.clear()
        return made
