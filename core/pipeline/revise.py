import asyncio
import dataclasses
import difflib
import re

from core.components.correction import correctors
from core.components.mixer import mixers
from core.components.registry import Partial, Transcribed, Translated
from core.components.transcription import transcribers
from core.components.translation import translators
from core.components.vad import detectors
from core.errors import ConfigError
from core.utils import audio as audio_mod
from core.utils import langs, logging, timing, turns

from . import pipelines, stages
from .base import Pipeline, Processor, RunsPer, Stage
from .cascade import SpeechProcessor
from .commit_controller import (
    ASCII_LETTER,
    CLAUSE_END,
    DANGLING_TAIL,
    EN_FILLER_COMMA,
    HANGUL_CHAR,
    KO_CLAUSE_EXCLUDE,
    KO_NUMBER_WORD,
    KO_SAFE_CLAUSE_END,
    PENDING_HOLDBACK_WORDS,
    SENTENCE_END,
    VAD_EARLY_SILENCE_SEC,
    CommitController,
    align_unspoken_suffix,
    bare_words,
    draft_source,
    find_safe_clause_cut,
    has_unstable_number_tail,
    lcp_length,
    next_commit_tokens,
)
from .memory import ConversationMemory
from .quality_gate import (
    LOOP_EDGE,
    LOOP_REPEATS,
    LOOP_WORD,
    MAX_LOOP_WORDS,
    MIN_LOOPED_WORDS,
    MIN_NEWCOMER_WORDS,
    MIN_WORDS_OUTSIDE_LOOP,
    NON_WORD,
    UNSPACED,
    QualityGate,
    find_loop,
    is_looping,
    norm_token,
    outside_loops,
    spoken_length,
)

log = logging.getLogger(__name__)

DRAFT_PATIENCE_SEC = 4.0


class RevisingTranslationProcessor(Processor):
    def start(self, *, languages: list[str], target_lang: str = "") -> None:
        super().start(languages=languages, target_lang=target_lang)
        self.cfg_settings = RevisingCascadePipeline.validate(dict(self.settings))
        self.target_lang = target_lang
        self.gate = QualityGate(
            min_confidence=self.cfg_settings["min_confidence"],
            newcomer_confidence=self.cfg_settings["newcomer_confidence"],
            unclear_confidence=self.cfg_settings["unclear_confidence"],
        )
        self.memory = ConversationMemory()
        self.memory.reset(languages=languages, target_lang=target_lang)
        self.controller = CommitController(self.cfg_settings)

    def accepts(self, item) -> bool:
        return isinstance(item, (Partial, Transcribed))

    async def process(self, item) -> list:
        if isinstance(item, Partial):
            return await self._process_partial(item)
        if isinstance(item, Transcribed):
            return [await self._process_transcribed(item)]
        return []

    def skip(self, item) -> None:
        if isinstance(item, Transcribed):
            self.memory.remember(item, item.original, self.gate)
            self.controller.reset()

    async def _process_partial(self, item: Partial) -> list:
        translator = self.parts.get("translation")
        if translator is None or getattr(translator, "degraded", False) or not self.target_lang:
            return []
        if item.target_lang or (item.language and item.language == self.target_lang):
            return []
        if not item.text.strip():
            self.controller.reset()
            return [
                Partial(
                    text="",
                    language=item.language,
                    seq=item.seq,
                    translation="",
                    committed_translation="",
                    target_lang=self.target_lang,
                )
            ]
        if self.gate.is_doubtful(item.text, item.confidence, self.memory.said_so_far):
            return []
        if self.gate.is_unclear(item.confidence):
            return []
        confirmed = item.confirmed.strip()
        pending = item.pending.strip()
        words_src = (
            draft_source(confirmed, pending, 4)
            if self.cfg_settings["draft_pending"] and (confirmed or pending)
            else item.text.strip()
        )
        clause_cut = 0
        if self.cfg_settings["clause_emit"]:
            cand_words = (f"{confirmed} {pending}".strip() or item.text.strip()).split()
            cut = find_safe_clause_cut(
                cand_words,
                self.cfg_settings["clause_min_words"],
                self.controller.clause_emitted_words,
            )
            if cut > 0:
                clause_src = " ".join(cand_words[:cut])
                confirmed_len = len(confirmed.split()) if confirmed else 0
                if cut <= confirmed_len or (
                    clause_src == self.controller.seen_clause_src
                    and item.decode_step != self.controller.seen_clause_step
                ):
                    words_src = clause_src
                    clause_cut = cut
                elif clause_src != self.controller.seen_clause_src:
                    self.controller.seen_clause_src = clause_src
                    self.controller.seen_clause_step = item.decode_step
        open_src = turns.without_needless_spaces(words_src)
        n_words = turns.word_count(open_src)
        if not open_src or open_src == self.controller.last_src:
            return []
        if not clause_cut and n_words < self.cfg_settings["min_src_words"]:
            return []
        if (
            not clause_cut
            and self.controller.last_src
            and n_words - self.controller.last_src_words < self.cfg_settings["src_step_words"]
            and not (self.cfg_settings["head_start"] and SENTENCE_END.search(open_src))
        ):
            return []
        force_prefix = self.cfg_settings["force_prefix"]
        prefix = " ".join(self.controller.spoken_tokens) if force_prefix and self.controller.spoken_tokens else ""
        kw = {"prefix": prefix} if prefix else {}
        try:
            draft_text, detected = await asyncio.wait_for(
                translator.translate(
                    open_src,
                    self.target_lang,
                    item.language or None,
                    context=self.memory.context_snapshot(),
                    **kw,
                ),
                DRAFT_PATIENCE_SEC,
            )
        except (TimeoutError, Exception):
            return []
        if not draft_text.strip() or (not item.language and detected == self.target_lang):
            return []
        lang = item.language or detected or ""
        new_tokens, provisional_tail = self.controller.evaluate_draft(
            open_src, n_words, draft_text, lang, clause_cut=clause_cut
        )
        out: list = []
        now = round(timing.elapsed() or 0.0, 4)
        if new_tokens:
            out.append(
                Translated(
                    original="",
                    translation=" ".join(new_tokens),
                    language=lang,
                    target_lang=self.target_lang,
                    commit_reason="lcp",
                    decision_audio_sec=0.0,
                    committed_elapsed_sec=now,
                    translated_elapsed_sec=now,
                )
            )
        elif self.cfg_settings["early_speak"] and not self.controller.early_emitted_src:
            ready_end = item.ready_end.strip()
            if not ready_end and item.ready_end_eol.strip() and item.vad_silence_sec >= VAD_EARLY_SILENCE_SEC:
                ready_end = item.ready_end_eol.strip()
            if ready_end:
                ready_words = (
                    f"{confirmed}{ready_end}"
                    if confirmed and ready_end[0] in ".?!。？！"
                    else f"{confirmed} {ready_end}".strip()
                )
                ready_src = turns.without_needless_spaces(ready_words)
                if ready_src == open_src and provisional_tail:
                    toks = provisional_tail.split()
                    self.controller.spoken_tokens.extend(toks)
                    self.controller.early_emitted_src = ready_src
                    self.controller.last_draft_text = ""
                    self.controller.drafts = []
                    provisional_tail = ""
                    out.append(
                        Translated(
                            original="",
                            translation=" ".join(toks),
                            language=lang,
                            target_lang=self.target_lang,
                            commit_reason="early",
                            decision_audio_sec=0.0,
                            committed_elapsed_sec=now,
                            translated_elapsed_sec=now,
                        )
                    )
        out.append(
            Partial(
                text=item.text,
                language=lang,
                seq=item.seq,
                translation=provisional_tail,
                committed_translation=" ".join(self.controller.spoken_tokens),
                target_lang=self.target_lang,
            )
        )
        return out

    async def _process_transcribed(self, item: Transcribed) -> Translated:
        spoken = list(self.controller.spoken_tokens)
        action = self.controller.reconcile_early_commit(item.original)
        last_src = self.controller.last_src
        last_draft = self.controller.last_draft_text
        last_lang = self.controller.last_draft_lang
        context = self.memory.context_snapshot()
        self.memory.remember(item, item.original, self.gate)
        self.controller.reset()
        shows_unproven = self.cfg_settings["unclear_confidence"] is not None and self.gate.is_unproven(
            item, self.memory.met_languages, self.memory.home_languages
        )
        unclear = not spoken and (self.gate.is_unclear(item.confidence) or shows_unproven)
        if not spoken and self.cfg_settings["min_confidence"] is not None and is_looping(item.original):
            rest = outside_loops(item.original)
            if turns.word_count(rest) >= MIN_WORDS_OUTSIDE_LOOP:
                item = dataclasses.replace(item, original=rest)
        if not spoken and (
            self.gate.is_doubtful(item.original, item.confidence, context)
            or (
                self.cfg_settings["unclear_confidence"] is None
                and self.gate.is_unproven(item, self.memory.met_languages, self.memory.home_languages)
            )
        ):
            return dataclasses.replace(stages.untranslated(item, self.target_lang), translation="")
        if action in ("skip_exact", "skip_close"):
            return Translated(
                original=item.original,
                translation="",
                language=item.language or last_lang,
                target_lang=self.target_lang,
                commit_reason=item.commit_reason,
                decision_audio_sec=item.decision_audio_sec,
                committed_elapsed_sec=item.committed_elapsed_sec,
                translated_elapsed_sec=timing.elapsed(),
            )
        use_prefix = self.cfg_settings["force_prefix"] and bool(spoken)
        if item.original.strip() and item.original.strip() == last_src and last_draft:
            text_out = last_draft
            if not use_prefix and spoken:
                text_out = " ".join(align_unspoken_suffix(spoken, text_out.split()))
            res = Translated(
                original=item.original,
                translation=text_out,
                language=item.language or last_lang,
                target_lang=self.target_lang,
                commit_reason=item.commit_reason,
                decision_audio_sec=item.decision_audio_sec,
                committed_elapsed_sec=item.committed_elapsed_sec,
                translated_elapsed_sec=timing.elapsed(),
            )
            return dataclasses.replace(res, unclear=True) if unclear and res.translation else res
        translator = self.parts.get("translation")
        if use_prefix and translator is not None and self.target_lang and item.language != self.target_lang:
            cont, detected = await translator.translate(
                item.original,
                self.target_lang,
                item.language or None,
                context=context,
                prefix=" ".join(spoken),
            )
            return Translated(
                original=item.original,
                translation=cont.strip(),
                language=item.language or detected or "",
                target_lang=self.target_lang,
                commit_reason=item.commit_reason,
                decision_audio_sec=item.decision_audio_sec,
                committed_elapsed_sec=item.committed_elapsed_sec,
                translated_elapsed_sec=timing.elapsed(),
            )
        translated = await stages.translate(
            self.parts, item, target_lang=self.target_lang, context=context
        )
        if spoken and translated.target_lang == self.target_lang:
            suffix = align_unspoken_suffix(spoken, translated.translation.split())
            translated = dataclasses.replace(translated, translation=" ".join(suffix))
        return dataclasses.replace(translated, unclear=True) if unclear and translated.translation else translated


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
        "agree_k": ("agree_k", int),
        "mask_k": ("mask_k", int),
        "min_src_words": ("min_src_words", int),
        "src_step_words": ("src_step_words", int),
        "min_emit_words": ("min_emit_words", int),
        "clause_snap": ("clause_snap", bool),
        "force_prefix": ("force_prefix", bool),
        "tail_mask": ("tail_mask", bool),
        "max_wait_words": ("max_wait_words", int),
        "async_revise": ("async_revise", bool),
        "async_commit": ("async_commit", bool),
        "fast_harvest": ("fast_harvest", bool),
        "draft_pending": ("draft_pending", bool),
        "head_start": ("head_start", bool),
        "sentence_slot": ("sentence_slot", bool),
        "early_speak": ("early_speak", bool),
        "clause_emit": ("clause_emit", bool),
        "clause_min_words": ("clause_min_words", int),
        "guard_ko_numbers": ("guard_ko_numbers", bool),
        "min_confidence": ("min_confidence", float),
        "newcomer_confidence": ("newcomer_confidence", float),
        "unclear_confidence": ("unclear_confidence", float),
        "translate_mixed": ("translate_mixed", bool),
    }

    @classmethod
    def validate(cls, leftover_options: dict) -> dict:
        unknown = sorted(set(leftover_options) - set(cls.SETTINGS))
        if unknown:
            raise ConfigError(
                f"pipeline: {cls.NAME!r} has no setting(s) {unknown} "
                f"(it accepts: {sorted(cls.SETTINGS)})"
            )
        out = {
            stored: read(leftover_options[key])
            for key, (stored, read) in cls.SETTINGS.items()
            if leftover_options.get(key) is not None
        }
        out.setdefault("agree_k", 2)
        out.setdefault("mask_k", 2)
        out.setdefault("min_src_words", 4)
        out.setdefault("src_step_words", 2)
        out.setdefault("min_emit_words", 2)
        out.setdefault("clause_snap", False)
        out.setdefault("force_prefix", False)
        out.setdefault("tail_mask", False)
        out.setdefault("max_wait_words", 0)
        out.setdefault("async_revise", False)
        out.setdefault("async_commit", False)
        out.setdefault("fast_harvest", False)
        out.setdefault("draft_pending", False)
        out.setdefault("head_start", False)
        out.setdefault("sentence_slot", False)
        out.setdefault("early_speak", False)
        out.setdefault("clause_emit", False)
        out.setdefault("clause_min_words", 4)
        out.setdefault("guard_ko_numbers", False)
        out.setdefault("min_confidence", None)
        out.setdefault("newcomer_confidence", None)
        out.setdefault("unclear_confidence", None)
        out.setdefault("translate_mixed", False)
        return out

    def start(self, *, languages: list[str], target_lang: str, own_lang: str | None = None) -> None:
        self._cancel_revise()
        self.target_lang = target_lang
        self.own_lang = own_lang
        self.said_so_far: list[str] = []
        self._reset_open()
        super().start(languages=languages, target_lang=target_lang)
        self.met_languages = self.home_languages = frozenset(langs.norm_code(code) for code in (*languages, target_lang, own_lang) if code)

    async def close(self) -> None:
        self._cancel_revise()
        await super().close()

    def _cancel_revise(self) -> None:
        task = getattr(self, "_revise_task", None)
        if task is not None and not task.done():
            task.cancel()
        self._revise_task = None
        self._revise_src = ""
        self._ahead_of = ""
        stask = getattr(self, "_sent_task", None)
        if stask is not None and not stask.done():
            stask.cancel()
        self._sent_task = None
        self._sent_src = ""
        for ctask in getattr(self, "_commit_tasks", ()):
            if not ctask.done():
                ctask.cancel()
        self._commit_tasks: list[asyncio.Task] = []

    def _reset_open(self) -> None:
        self.last_src = ""
        self.last_src_words = 0
        self.last_draft_text = ""
        self.last_draft_lang = ""
        self.drafts: list[list[str]] = []
        self.spoken_tokens: list[str] = []
        self._sent_src = ""
        self._revise_src = ""
        self._sent_ready: tuple[str, str, str, str, float | None] | None = None
        self._early_emitted_src = ""
        self._ready_end_src = ""
        self._ready_end_audio_sec = 0.0
        self._ready_end_elapsed = 0.0
        self._clause_emitted_words = 0
        self._seen_clause_src = ""
        self._seen_clause_step = -1

    async def listen(self, audio: bytes) -> list:
        if not self.settings["async_revise"] and not self.settings["async_commit"]:
            produced = await stages.hear(self.parts, audio)
            out = await self._translated(produced)
            speculative = await self._maybe_revise()
            if speculative is not None:
                out.append(speculative)
            return out
        out = await self._harvest_commits(wait=False)
        if not self._commit_tasks:
            spec = await self._harvest_revise(wait=False)
            if spec is not None:
                out.append(spec)
            await self._harvest_sentence(wait=False)
            early = self._maybe_early_speak()
            if early is not None:
                out.append(early)
        produced = await stages.hear(self.parts, audio)
        if any(isinstance(item, Transcribed) for item in produced):
            if self.settings["async_commit"]:
                self._enqueue_commits(produced, out)
                if self.settings["fast_harvest"]:
                    await asyncio.sleep(0)
                    out.extend(await self._harvest_commits(wait=False))
            else:
                spec = await self._harvest_revise(wait=True)
                if spec is not None:
                    out.append(spec)
                await self._harvest_sentence(wait=True)
                out.extend(await self._translated(produced))
        else:
            out.extend(produced)
            if not self._commit_tasks:
                spec = await self._harvest_revise(wait=False)
                if spec is not None:
                    out.append(spec)
                await self._harvest_sentence(wait=False)
                early = self._maybe_early_speak()
                if early is not None:
                    out.append(early)
        if self.settings["async_revise"] and self._revise_task is None and not self._early_emitted_src:
            job = self._prepare_revise()
            if job is not None:
                self._revise_task = asyncio.create_task(self._run_revise(job))
                self._revise_src = job["open_src"]
                self._ahead_of = job["open_src"] if job["ahead"] else ""
        if self.settings["sentence_slot"] and self._sent_task is None and not self._early_emitted_src:
            sjob = self._prepare_sentence()
            if sjob is not None:
                self._sent_task = asyncio.create_task(self._run_revise(sjob))
                self._sent_src = sjob["open_src"]
        return out

    async def finish(self) -> list:
        out = await self._harvest_commits(wait=True)
        if self.settings["async_revise"]:
            spec = await self._harvest_revise(wait=True)
            if spec is not None:
                out.append(spec)
        if self.settings["sentence_slot"]:
            await self._harvest_sentence(wait=True)
        out.extend(await self._translated(await stages.finish(self.parts)))
        return out

    def _enqueue_commits(self, produced: list, out: list) -> None:
        for item in produced:
            out.append(item)
            if not isinstance(item, Transcribed):
                continue
            snap = {
                "last_src": self.last_src,
                "last_draft_text": self.last_draft_text,
                "last_draft_lang": self.last_draft_lang,
                "drafts": [list(d) for d in self.drafts],
                "spoken_tokens": list(self.spoken_tokens),
                "context": list(self.said_so_far),
                "met_languages": self.met_languages,
                "early_emitted_src": self._early_emitted_src,
            }
            in_flight = self._revise_task
            self._revise_task = None
            self._revise_src = ""
            if in_flight is not None and self._ahead_of and self._ahead_of != item.original.strip():
                in_flight.cancel()
                in_flight = None
            sent_flight = self._sent_task
            self._sent_task = None
            if sent_flight is not None and self._sent_src != item.original.strip():
                sent_flight.cancel()
                sent_flight = None
            self._remember(item, item.original)
            self._reset_open()
            self._commit_tasks.append(
                asyncio.create_task(self._run_commit(item, snap, in_flight, sent_flight))
            )

    async def _harvest_commits(self, *, wait: bool) -> list:
        out: list = []
        while self._commit_tasks and (wait or self._commit_tasks[0].done()):
            task = self._commit_tasks.pop(0)
            out.extend(await task)
        return out

    async def _run_commit(
        self,
        item: Transcribed,
        snap: dict,
        in_flight: asyncio.Task | None,
        sent_flight: asyncio.Task | None = None,
    ) -> list:
        emitted: list = []
        if in_flight is not None:
            spec = self._apply_revise_to(snap, await in_flight)
            if spec is not None:
                emitted.append(spec)
        if sent_flight is not None:
            self._apply_sentence_to(snap, await sent_flight)
        translated = await self._translate_one(
            item,
            last_src=snap["last_src"],
            last_draft_text=snap["last_draft_text"],
            last_draft_lang=snap["last_draft_lang"],
            spoken_tokens=snap["spoken_tokens"],
            context=snap["context"],
            met_languages=snap["met_languages"],
            early_emitted_src=snap.get("early_emitted_src", ""),
        )
        emitted.append(translated)
        return emitted

    async def _translate_one(self, item: Transcribed, *, spoken_tokens: list[str], **state) -> Translated:
        translated = await self._translate_sure(item, spoken_tokens=spoken_tokens, **state)
        shows_unproven = self.settings["unclear_confidence"] is not None and self._is_unproven(item, state.get("met_languages", frozenset()))
        unclear = not spoken_tokens and bool(translated.translation) and (self._is_unclear(item.confidence) or shows_unproven)
        return dataclasses.replace(translated, unclear=True) if unclear else translated

    async def _translate_sure(
        self,
        item: Transcribed,
        *,
        last_src: str,
        last_draft_text: str | None,
        last_draft_lang: str,
        spoken_tokens: list[str],
        context: list[str],
        met_languages: frozenset[str] = frozenset(),
        early_emitted_src: str = "",
    ) -> Translated:
        target = langs.pick_target(
            item.language, lang=self.own_lang or "", target_lang=self.target_lang
        )
        if not spoken_tokens and self.settings["min_confidence"] is not None and is_looping(item.original):
            rest = outside_loops(item.original)
            if turns.word_count(rest) >= MIN_WORDS_OUTSIDE_LOOP:
                translated = await self._translate_sure(
                    dataclasses.replace(item, original=rest),
                    last_src="",
                    last_draft_text="",
                    last_draft_lang="",
                    spoken_tokens=[],
                    context=context,
                    met_languages=met_languages,
                )
                return dataclasses.replace(translated, original=item.original)
        if not spoken_tokens and (
            self._is_doubtful(item.original, item.confidence, context)
            or (self.settings["unclear_confidence"] is None and self._is_unproven(item, met_languages))
        ):
            return dataclasses.replace(stages.untranslated(item, target), translation="")
        spoken_language = item.language
        if self.settings["translate_mixed"] and spoken_language == target and turns.has_foreign_words(item.original, target):
            item = dataclasses.replace(item, language="")
        use_prefix = self.settings["force_prefix"] and bool(spoken_tokens)
        translator = self.parts.get("translation")
        if early_emitted_src and item.original.strip() and target != item.language:
            orig_b = bare_words(item.original)
            early_b = bare_words(early_emitted_src)
            if orig_b == early_b:
                return Translated(
                    original=item.original,
                    translation="",
                    language=spoken_language or last_draft_lang,
                    target_lang=target,
                    commit_reason=item.commit_reason,
                    decision_audio_sec=item.decision_audio_sec,
                    committed_elapsed_sec=item.committed_elapsed_sec,
                    translated_elapsed_sec=timing.elapsed(),
                )
            is_strict_append = len(orig_b) > len(early_b) and orig_b[: len(early_b)] == early_b
            if not is_strict_append and len(orig_b) <= len(early_b) + 1:
                ratio = difflib.SequenceMatcher(None, early_b, orig_b, autojunk=False).ratio()
                log.info("[EARLY-SPEAK-DIFF] ratio=%.2f early=%r -> final=%r", ratio, early_emitted_src, item.original)
                if ratio >= 0.70:
                    return Translated(
                        original=item.original,
                        translation="",
                        language=spoken_language or last_draft_lang,
                        target_lang=target,
                        commit_reason=item.commit_reason,
                        decision_audio_sec=item.decision_audio_sec,
                        committed_elapsed_sec=item.committed_elapsed_sec,
                        translated_elapsed_sec=timing.elapsed(),
                    )
            else:
                log.info("[EARLY-SPEAK-EXTEND] early=%r -> final=%r", early_emitted_src, item.original)
        if (
            item.original.strip()
            and item.original.strip() == last_src
            and last_draft_text is not None
            and target != item.language
        ):
            text_out = last_draft_text
            if not use_prefix and spoken_tokens:
                text_out = " ".join(align_unspoken_suffix(spoken_tokens, text_out.split()))
            return Translated(
                original=item.original,
                translation=text_out,
                language=spoken_language or last_draft_lang,
                target_lang=target,
                commit_reason=item.commit_reason,
                decision_audio_sec=item.decision_audio_sec,
                committed_elapsed_sec=item.committed_elapsed_sec,
                translated_elapsed_sec=timing.elapsed(),
            )
        if use_prefix and translator is not None and target and item.language != target:
            cont, detected = await translator.translate(
                item.original,
                target,
                item.language or None,
                context=context,
                prefix=" ".join(spoken_tokens),
            )
            return Translated(
                original=item.original,
                translation=cont.strip(),
                language=spoken_language or detected or "",
                target_lang=target,
                commit_reason=item.commit_reason,
                decision_audio_sec=item.decision_audio_sec,
                committed_elapsed_sec=item.committed_elapsed_sec,
                translated_elapsed_sec=timing.elapsed(),
            )
        translated = await stages.translate(
            self.parts, item, target_lang=target, context=context
        )
        if spoken_tokens and translated.target_lang == target:
            suffix = align_unspoken_suffix(spoken_tokens, translated.translation.split())
            translated = dataclasses.replace(translated, translation=" ".join(suffix))
        return dataclasses.replace(translated, language=spoken_language or translated.language)

    async def _translated(self, produced: list) -> list:
        out = []
        for item in produced:
            out.append(item)
            if not isinstance(item, Transcribed):
                continue
            translated = await self._translate_one(
                item,
                last_src=self.last_src,
                last_draft_text=self.last_draft_text,
                last_draft_lang=self.last_draft_lang,
                spoken_tokens=self.spoken_tokens,
                context=list(self.said_so_far),
                met_languages=self.met_languages,
                early_emitted_src=self._early_emitted_src,
            )
            self._remember(item, translated.original)
            self._reset_open()
            out.append(translated)
        return out

    def _is_doubtful(self, text: str, confidence: float | None, context: list[str]) -> bool:
        limit = self.settings["min_confidence"]
        if limit is None:
            return False
        if confidence is not None and confidence < limit:
            return True
        is_long = len(text.split()) * LOOP_REPEATS >= MIN_LOOPED_WORDS
        repeats = context[-(LOOP_REPEATS - 1) :] == [text] * (LOOP_REPEATS - 1)
        return is_looping(text) or (is_long and repeats)

    def _is_unproven(self, item: Transcribed, met: frozenset[str]) -> bool:
        limit = self.settings["newcomer_confidence"]
        if limit is None or item.confidence is None or not item.language or item.language in self.home_languages:
            return False
        if item.language in met:
            return False
        return item.confidence < limit or spoken_length(item.original) < MIN_NEWCOMER_WORDS

    def _is_unclear(self, confidence: float | None) -> bool:
        limit = self.settings["unclear_confidence"]
        return limit is not None and confidence is not None and confidence < limit

    def _remember(self, item: Transcribed, original: str) -> None:
        if not original or self._is_doubtful(item.original, item.confidence, []) or self._is_unproven(item, self.met_languages):
            return
        self.said_so_far.append(original)
        if item.language:
            self.met_languages |= {item.language}

    @staticmethod
    def _has_language_turn(tr, text: str) -> bool:
        words = text.split()
        heard = [*tr.confirmed_languages, *[tr.word_language_heard()] * len(words)]
        return bool(turns.language_turns(words, heard[: len(words)]))

    def _open_language(self, text: str) -> str:
        tr = self.parts["transcription"]
        word_langs = getattr(tr, "confirmed_languages", None) or []
        candidates = getattr(tr, "candidates", None) or []
        fallback = getattr(tr, "language", "") or ""
        if getattr(tr, "settings", {}).get("open_languages", False):
            heard = tr.word_language_heard()
            words = text.split()
            return turns.spoken_language(words, (word_langs + [heard] * len(words))[: len(words)])
        script_guard = bool(getattr(tr, "settings", {}).get("script_language_guard", False))
        if script_guard and candidates and any(c.isalpha() for c in text):
            present = [lang for lang in candidates if langs.alphabet_ratio(text, lang) > 0]
            if len(present) == 1:
                return present[0]
            return ""
        if candidates and sum(langs.alphabet_ratio(text, lang) > 0 for lang in candidates) > 1:
            return ""
        counts: dict[str, int] = {}
        last: dict[str, int] = {}
        for i, lang in enumerate(word_langs):
            if lang:
                counts[lang] = counts.get(lang, 0) + 1
                last[lang] = i
        if not counts:
            return fallback
        return max(counts, key=lambda lang: (counts[lang], last[lang]))

    def _prepare_revise(self) -> dict | None:
        translator = self.parts.get("translation")
        if translator is None or getattr(translator, "degraded", False):
            return None
        tr = self.parts["transcription"]
        confirmed_str = (getattr(tr, "confirmed", "") or "").strip()
        pending_str = (getattr(tr, "pending", "") or "").strip()
        words_src = confirmed_str
        if self.settings["draft_pending"]:
            min_commit_words = getattr(tr, "settings", {}).get("min_commit_words", 0)
            words_src = draft_source(confirmed_str, pending_str, min_commit_words)
        clause_cut = 0
        if self.settings["clause_emit"]:
            cand_words = (f"{confirmed_str} {pending_str}".strip()).split()
            cut = find_safe_clause_cut(cand_words, self.settings["clause_min_words"], self._clause_emitted_words)
            if cut > 0:
                clause_src = " ".join(cand_words[:cut])
                confirmed_len = len(confirmed_str.split()) if confirmed_str else 0
                step = getattr(tr, "decode_step", 0)
                if cut <= confirmed_len:
                    stable = True
                elif clause_src == self._seen_clause_src and step != self._seen_clause_step:
                    stable = True
                else:
                    if clause_src != self._seen_clause_src:
                        self._seen_clause_src = clause_src
                        self._seen_clause_step = step
                    stable = False
                if stable and clause_src != self.last_src:
                    words_src = clause_src
                    clause_cut = cut
        open_src = turns.without_needless_spaces(words_src)
        if not open_src or open_src == self.last_src:
            return None
        if self.settings["min_confidence"] is not None and self._is_doubtful(
            open_src, tr.open_confidence(), self.said_so_far
        ):
            return None
        if getattr(tr, "settings", {}).get("split_language_turns", False) and self._has_language_turn(tr, words_src):
            return None
        n_words = turns.word_count(open_src)
        if not clause_cut and n_words < self.settings["min_src_words"]:
            return None
        ahead = not clause_cut and bool(self.last_src) and n_words - self.last_src_words < self.settings["src_step_words"]
        if ahead and (
            self.settings["sentence_slot"]
            or not (self.settings["head_start"] and SENTENCE_END.search(open_src))
        ):
            return None
        src_lang = self._open_language(words_src)
        if src_lang and self.settings["newcomer_confidence"] is not None and src_lang not in self.met_languages:
            return None
        if self.settings["unclear_confidence"] is not None and self._is_unclear(tr.open_confidence()):
            return None
        target = langs.pick_target(
            src_lang, lang=self.own_lang or "", target_lang=self.target_lang
        )
        if not target or (src_lang and src_lang == target):
            return None
        fed = getattr(tr, "fed_samples", 0)
        force_prefix = self.settings["force_prefix"]
        prefix = " ".join(self.spoken_tokens) if force_prefix and self.spoken_tokens else ""
        return {
            "open_src": open_src,
            "n_words": n_words,
            "ahead": ahead,
            "clause_cut": clause_cut,
            "src_lang": src_lang,
            "target": target,
            "audio_sec": round(fed / audio_mod.SAMPLING_RATE, 3),
            "committed_elapsed": round(timing.elapsed() or 0.0, 4),
            "prefix": prefix,
            "spoken_len": len(self.spoken_tokens),
            "context": list(self.said_so_far),
        }

    def _prepare_sentence(self) -> dict | None:
        translator = self.parts.get("translation")
        if translator is None or getattr(translator, "degraded", False):
            return None
        tr = self.parts["transcription"]
        confirmed = (getattr(tr, "confirmed", "") or "").strip()
        pending = (getattr(tr, "pending", "") or "").strip()
        min_commit_words = getattr(tr, "settings", {}).get("min_commit_words", 0)
        words_src = draft_source(confirmed, pending, min_commit_words) if self.settings["draft_pending"] else confirmed
        open_src = turns.without_needless_spaces(words_src)
        if not open_src or not SENTENCE_END.search(open_src):
            return None
        if open_src == self._sent_src or open_src == self.last_src or open_src == self._revise_src:
            return None
        if self._revise_task is None and turns.word_count(open_src) - self.last_src_words >= self.settings["src_step_words"]:
            return None
        n_words = turns.word_count(open_src)
        if n_words < max(min_commit_words, 1):
            return None
        if self.settings["min_confidence"] is not None and self._is_doubtful(
            open_src, tr.open_confidence(), self.said_so_far
        ):
            return None
        if getattr(tr, "settings", {}).get("split_language_turns", False) and self._has_language_turn(tr, words_src):
            return None
        src_lang = self._open_language(words_src)
        if src_lang and self.settings["newcomer_confidence"] is not None and src_lang not in self.met_languages:
            return None
        if self.settings["unclear_confidence"] is not None and self._is_unclear(tr.open_confidence()):
            return None
        target = langs.pick_target(
            src_lang, lang=self.own_lang or "", target_lang=self.target_lang
        )
        if not target or (src_lang and src_lang == target):
            return None
        fed = getattr(tr, "fed_samples", 0)
        force_prefix = self.settings["force_prefix"]
        prefix = " ".join(self.spoken_tokens) if force_prefix and self.spoken_tokens else ""
        return {
            "open_src": open_src,
            "n_words": n_words,
            "ahead": True,
            "src_lang": src_lang,
            "target": target,
            "audio_sec": round(fed / audio_mod.SAMPLING_RATE, 3),
            "committed_elapsed": round(timing.elapsed() or 0.0, 4),
            "prefix": prefix,
            "spoken_len": len(self.spoken_tokens),
            "context": list(self.said_so_far),
        }

    def _apply_sentence_to(
        self, state: dict, result: tuple[dict, str, str, float | None]
    ) -> tuple[str, str, str, str, float | None] | None:
        job, draft_text, detected, done_elapsed = result
        if job.get("spoken_len", len(state["spoken_tokens"])) != len(state["spoken_tokens"]):
            return None
        src_lang, target = job["src_lang"], job["target"]
        if not draft_text.strip() or (not src_lang and detected == target):
            return None
        lang = src_lang or detected or ""
        state["last_src"] = job["open_src"]
        state["last_draft_text"] = draft_text.strip()
        state["last_draft_lang"] = lang
        return (job["open_src"], draft_text.strip(), lang, target, done_elapsed)

    async def _harvest_sentence(self, *, wait: bool) -> None:
        task = getattr(self, "_sent_task", None)
        if task is None or (not wait and not task.done()):
            return
        self._sent_task = None
        state = {
            "last_src": self.last_src,
            "last_draft_text": self.last_draft_text,
            "last_draft_lang": self.last_draft_lang,
            "spoken_tokens": self.spoken_tokens,
        }
        ready = self._apply_sentence_to(state, await task)
        if ready is None:
            self._sent_src = ""
            return
        self.last_src = state["last_src"]
        self.last_draft_text = state["last_draft_text"]
        self.last_draft_lang = state["last_draft_lang"]
        self._sent_ready = ready

    def _vad_silence_sec(self) -> float:
        vad = self.parts.get("vad")
        if vad is None:
            return 0.0
        consumed = getattr(vad, "consumed", 0)
        voiced_until = getattr(vad, "voiced_until", 0.0)
        if consumed <= 0 or voiced_until <= 0.0:
            return 0.0
        return max(0.0, consumed / audio_mod.SAMPLING_RATE - voiced_until)

    def _maybe_early_speak(self) -> Translated | None:
        if not self.settings["early_speak"] or self._early_emitted_src:
            return None
        tr = self.parts["transcription"]
        ready_end = (getattr(tr, "ready_end", "") or "").strip()
        if not ready_end:
            ready_eol = (getattr(tr, "ready_end_eol", "") or "").strip()
            if ready_eol and self._vad_silence_sec() >= VAD_EARLY_SILENCE_SEC:
                ready_end = ready_eol
        if not ready_end:
            self._ready_end_src = ""
            return None
        confirmed = (getattr(tr, "confirmed", "") or "").strip()
        if confirmed and ready_end[0] in ".?!。？！":
            words_src = f"{confirmed}{ready_end}"
        else:
            words_src = f"{confirmed} {ready_end}".strip()
        ready_src = turns.without_needless_spaces(words_src)
        min_commit_words = getattr(tr, "settings", {}).get("min_commit_words", 0)
        if not ready_src or turns.word_count(ready_src) < max(min_commit_words, 1):
            return None
        if self.settings["min_confidence"] is not None and self._is_doubtful(
            ready_src, tr.open_confidence(), self.said_so_far
        ):
            return None
        if getattr(tr, "settings", {}).get("split_language_turns", False) and self._has_language_turn(tr, words_src):
            return None
        src_lang = self._open_language(words_src)
        if src_lang and self.settings["newcomer_confidence"] is not None and src_lang not in self.met_languages:
            return None
        if self.settings["unclear_confidence"] is not None and self._is_unclear(tr.open_confidence()):
            return None
        target = langs.pick_target(
            src_lang, lang=self.own_lang or "", target_lang=self.target_lang
        )
        if not target or (src_lang and src_lang == target):
            return None
        if ready_src != self._ready_end_src:
            self._ready_end_src = ready_src
            fed = getattr(tr, "fed_samples", 0)
            self._ready_end_audio_sec = round(fed / audio_mod.SAMPLING_RATE, 3)
            self._ready_end_elapsed = round(timing.elapsed() or 0.0, 4)
        text, lang, done_elapsed = "", "", None
        if self._sent_ready is not None and self._sent_ready[0] == ready_src:
            _, text, lang, target, done_elapsed = self._sent_ready
        elif self.last_src == ready_src and self.last_draft_text:
            text, lang = self.last_draft_text, self.last_draft_lang
            done_elapsed = timing.elapsed()
        else:
            return None
        if self.spoken_tokens and not self.settings["force_prefix"]:
            emit_tokens = align_unspoken_suffix(self.spoken_tokens, text.split())
        else:
            emit_tokens = text.split()
        if not emit_tokens:
            return None
        emit_text = " ".join(emit_tokens)
        self.spoken_tokens.extend(emit_tokens)
        self._early_emitted_src = ready_src
        self.last_src = ready_src
        self.last_draft_text = ""
        self.last_draft_lang = lang
        self.drafts = []
        self._sent_ready = None
        done_ts = max(done_elapsed or 0.0, self._ready_end_elapsed)
        return Translated(
            original="",
            translation=emit_text,
            language=lang,
            target_lang=target,
            commit_reason="early",
            decision_audio_sec=self._ready_end_audio_sec,
            committed_elapsed_sec=self._ready_end_elapsed,
            translated_elapsed_sec=done_ts,
        )

    async def _run_revise(self, job: dict) -> tuple[dict, str, str, float | None]:
        translator = self.parts["translation"]
        spoken = {"prefix": job["prefix"]} if job["prefix"] else {}
        draft = translator.translate(
            job["open_src"], job["target"], job["src_lang"] or None, context=job["context"], **spoken
        )
        try:
            draft_text, detected = await asyncio.wait_for(draft, DRAFT_PATIENCE_SEC)
        except TimeoutError:
            draft_text, detected = "", ""
        return job, draft_text, detected, timing.elapsed()

    def _apply_revise_to(
        self, state: dict, result: tuple[dict, str, str, float | None]
    ) -> Translated | None:
        job, draft_text, detected, done_elapsed = result
        if job.get("spoken_len", len(state["spoken_tokens"])) != len(state["spoken_tokens"]):
            return None
        src_lang, target = job["src_lang"], job["target"]
        if not src_lang and detected == target:
            return None
        state["last_src"] = job["open_src"]
        state["last_draft_text"] = draft_text.strip() or None
        state["last_draft_lang"] = src_lang or detected or ""
        if job["ahead"] or not draft_text.strip():
            return None
        force_prefix = self.settings["force_prefix"]
        draft_tokens = draft_text.split()
        clause_cut = job.get("clause_cut", 0)
        if clause_cut > 0 and not has_unstable_number_tail(job["open_src"]):
            new_tokens = draft_tokens if force_prefix else align_unspoken_suffix(state["spoken_tokens"], draft_tokens)
            if len(new_tokens) >= 2:
                state["spoken_tokens"].extend(new_tokens)
                state["drafts"] = []
                state["last_draft_text"] = ""
                if "clause_emitted_words" in state:
                    state["clause_emitted_words"] = max(state["clause_emitted_words"], clause_cut)
                return Translated(
                    original="",
                    translation=" ".join(new_tokens),
                    language=state["last_draft_lang"],
                    target_lang=target,
                    commit_reason="lcp",
                    decision_audio_sec=job["audio_sec"],
                    committed_elapsed_sec=job["committed_elapsed"],
                    translated_elapsed_sec=done_elapsed,
                )
        if self.settings["guard_ko_numbers"] and has_unstable_number_tail(job["open_src"]):
            return None
        state["drafts"] = (state["drafts"] + [draft_tokens])[-self.settings["agree_k"] :]
        new_tokens = next_commit_tokens(
            state["drafts"],
            [] if force_prefix else state["spoken_tokens"],
            agree_k=self.settings["agree_k"],
            mask_k=self.settings["mask_k"],
            min_emit=self.settings["min_emit_words"],
            clause_snap=self.settings["clause_snap"],
            tail_mask=self.settings["tail_mask"],
            max_wait_words=self.settings["max_wait_words"],
        )
        if not new_tokens:
            return None
        state["spoken_tokens"].extend(new_tokens)
        if force_prefix:
            cut = len(new_tokens)
            state["drafts"] = [d[cut:] for d in state["drafts"] if len(d) >= cut]
            state["last_draft_text"] = " ".join(draft_tokens[cut:])
        return Translated(
            original="",
            translation=" ".join(new_tokens),
            language=state["last_draft_lang"],
            target_lang=target,
            commit_reason="lcp",
            decision_audio_sec=job["audio_sec"],
            committed_elapsed_sec=job["committed_elapsed"],
            translated_elapsed_sec=done_elapsed,
        )

    def _apply_revise(self, result: tuple[dict, str, str, float | None]) -> Translated | None:
        state = {
            "last_src": self.last_src,
            "last_draft_text": self.last_draft_text,
            "last_draft_lang": self.last_draft_lang,
            "drafts": self.drafts,
            "spoken_tokens": self.spoken_tokens,
            "clause_emitted_words": self._clause_emitted_words,
        }
        out = self._apply_revise_to(state, result)
        job = result[0]
        if state["last_src"] == job["open_src"]:
            self.last_src = state["last_src"]
            if not job["ahead"]:
                self.last_src_words = job["n_words"]
            self.last_draft_text = state["last_draft_text"]
            self.last_draft_lang = state["last_draft_lang"]
            self.drafts = state["drafts"]
            self._clause_emitted_words = state["clause_emitted_words"]
        return out

    async def _harvest_revise(self, *, wait: bool) -> Translated | None:
        task = getattr(self, "_revise_task", None)
        if task is None or (not wait and not task.done()):
            return None
        self._revise_task = None
        self._revise_src = ""
        return self._apply_revise(await task)

    async def _maybe_revise(self) -> Translated | None:
        job = self._prepare_revise()
        if job is None:
            return None
        return self._apply_revise(await self._run_revise(job))
