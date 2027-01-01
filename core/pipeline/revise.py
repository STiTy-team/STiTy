import asyncio
import dataclasses
import difflib

from core.components.correction import correctors
from core.components.mixer import mixers
from core.components.registry import Transcribed, Translated
from core.components.transcription import transcribers
from core.components.translation import translators
from core.components.vad import detectors
from core.errors import ConfigError
from core.utils import audio as audio_mod
from core.utils import langs, logging, timing, turns

from . import pipelines, stages
from .base import Pipeline, RunsPer, Stage
from .cascade import SpeechProcessor
from .commit_controller import (
    SENTENCE_END,
    VAD_EARLY_SILENCE_SEC,
    align_unspoken_suffix,
    bare_words,
    draft_source,
    find_safe_clause_cut,
    has_unstable_number_tail,
    lcp_length,
    next_commit_tokens,
    same_utterance,
)
from .memory import ConversationMemory
from .quality_gate import (
    MIN_WORDS_OUTSIDE_LOOP,
    QualityGate,
    is_looping,
    outside_loops,
)
from .revising_processor import DEFAULTS, DRAFT_PATIENCE_SEC, RevisingTranslationProcessor

log = logging.getLogger(__name__)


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
        "context_with_translations": ("context_with_translations", bool),
        "context_with_speakers": ("context_with_speakers", bool),
        "stream_drafts": ("stream_drafts", bool),
        "number_check": ("number_check", bool),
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
            **DEFAULTS,
            **{
                stored: read(leftover_options[key])
                for key, (stored, read) in cls.SETTINGS.items()
                if leftover_options.get(key) is not None
            },
        }
        return out

    def start(self, *, languages: list[str], target_lang: str, own_lang: str | None = None) -> None:
        self._cancel_revise()
        self.target_lang = target_lang
        self.own_lang = own_lang
        self.gate = QualityGate(
            min_confidence=self.settings["min_confidence"],
            newcomer_confidence=self.settings["newcomer_confidence"],
            unclear_confidence=self.settings["unclear_confidence"],
        )
        self.memory = ConversationMemory()
        self.memory.reset(languages=languages, target_lang=target_lang, own_lang=own_lang)
        self.said_so_far = self.memory.said_so_far
        self._reset_open()
        self._lines_dropped = 0
        super().start(languages=languages, target_lang=target_lang)
        self.home_languages = self.memory.home_languages
        self.met_languages = self.memory.met_languages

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
        only_dropped = self._dropped_lines() and not any(isinstance(item, Transcribed) for item in produced)
        if only_dropped:
            self._forget_open_line()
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
                cached_clause = self._maybe_cached_clause_emit()
                if cached_clause is not None:
                    out.append(cached_clause)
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

    def _dropped_lines(self) -> bool:
        before, self._lines_dropped = self._lines_dropped, getattr(self.parts["transcription"], "lines_dropped", 0)
        return self._lines_dropped != before

    def _forget_open_line(self) -> None:
        for task in (self._revise_task, self._sent_task):
            if task is not None:
                task.cancel()
        self._revise_task = self._sent_task = None
        self._ahead_of = ""
        self._reset_open()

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
                "context": self._mt_context(),
                "source_context": list(self.said_so_far),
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
            source_context=snap.get("source_context"),
            met_languages=snap["met_languages"],
            early_emitted_src=snap.get("early_emitted_src", ""),
        )
        if hasattr(self, "memory"):
            self.memory.record_translation(
                item.original, " ".join([*snap["spoken_tokens"], translated.translation]).strip()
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
        source_context: list[str] | None = None,
        met_languages: frozenset[str] = frozenset(),
        early_emitted_src: str = "",
    ) -> Translated:
        doubt_context = source_context if source_context is not None else context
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
                    source_context=doubt_context,
                    met_languages=met_languages,
                )
                return dataclasses.replace(translated, original=item.original)
        if not spoken_tokens and (
            self._is_doubtful(item.original, item.confidence, doubt_context)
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
                    speaker=item.speaker,
                )
            is_strict_append = len(orig_b) > len(early_b) and orig_b[: len(early_b)] == early_b
            if not is_strict_append and len(orig_b) <= len(early_b) + 1:
                ratio = difflib.SequenceMatcher(None, early_b, orig_b, autojunk=False).ratio()
                log.info("[EARLY-SPEAK-DIFF] ratio=%.2f early=%r -> final=%r", ratio, logging.said(early_emitted_src), logging.said(item.original))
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
                        speaker=item.speaker,
                    )
            else:
                log.info("[EARLY-SPEAK-EXTEND] early=%r -> final=%r", logging.said(early_emitted_src), logging.said(item.original))
        if (
            item.original.strip()
            and same_utterance(item.original, last_src)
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
                speaker=item.speaker,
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
                speaker=item.speaker,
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
                context=self._mt_context(),
                source_context=list(self.said_so_far),
                met_languages=self.met_languages,
                early_emitted_src=self._early_emitted_src,
            )
            full_tr = " ".join([*self.spoken_tokens, translated.translation]).strip()
            self._remember(item, translated.original)
            if hasattr(self, "memory"):
                self.memory.record_translation(translated.original, full_tr)
            self._reset_open()
            out.append(translated)
        return out

    def _gate(self) -> QualityGate:
        gate = getattr(self, "gate", None)
        if gate is None:
            gate = QualityGate(
                min_confidence=self.settings["min_confidence"],
                newcomer_confidence=self.settings["newcomer_confidence"],
                unclear_confidence=self.settings["unclear_confidence"],
            )
            self.gate = gate
        return gate

    def _is_doubtful(self, text: str, confidence: float | None, context: list[str]) -> bool:
        return self._gate().is_doubtful(text, confidence, context)

    def _is_unproven(self, item: Transcribed, met: frozenset[str]) -> bool:
        return self._gate().is_unproven(item, met, getattr(self, "home_languages", frozenset()))

    def _is_unclear(self, confidence: float | None) -> bool:
        return self._gate().is_unclear(confidence)

    def _mt_context(self) -> list[str]:
        if hasattr(self, "memory"):
            return self.memory.context_snapshot(
                with_translations=self.settings.get("context_with_translations", False),
                with_speakers=self.settings.get("context_with_speakers", False),
            )
        return list(self.said_so_far)

    def _remember(self, item: Transcribed, original: str) -> None:
        if hasattr(self, "memory"):
            self.memory.remember(item, original, self._gate())
            self.met_languages = self.memory.met_languages
            return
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

    def _build_draft_job(
        self,
        tr,
        words_src: str,
        open_src: str,
        n_words: int,
        *,
        ahead: bool,
        clause_cut: int = 0,
    ) -> dict | None:
        is_unvoiced = getattr(tr, "is_open_line_unvoiced", None)
        if is_unvoiced is not None and is_unvoiced():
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
            "ahead": ahead,
            "clause_cut": clause_cut,
            "src_lang": src_lang,
            "target": target,
            "audio_sec": round(fed / audio_mod.SAMPLING_RATE, 3),
            "committed_elapsed": round(timing.elapsed() or 0.0, 4),
            "prefix": prefix,
            "spoken_len": len(self.spoken_tokens),
            "context": self._mt_context(),
        }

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
        n_words = turns.word_count(open_src)
        if not clause_cut and n_words < self.settings["min_src_words"]:
            return None
        ahead = not clause_cut and bool(self.last_src) and n_words - self.last_src_words < self.settings["src_step_words"]
        if ahead and (
            self.settings["sentence_slot"]
            or not (self.settings["head_start"] and SENTENCE_END.search(open_src))
        ):
            return None
        return self._build_draft_job(tr, words_src, open_src, n_words, ahead=ahead, clause_cut=clause_cut)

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
        n_words = turns.word_count(open_src)
        if n_words < max(min_commit_words, 1):
            return None
        if (
            self._revise_task is None
            and n_words >= self.settings["min_src_words"]
            and n_words - self.last_src_words >= self.settings["src_step_words"]
        ):
            return None
        return self._build_draft_job(tr, words_src, open_src, n_words, ahead=True)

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
        if consumed <= 0 or not voiced_until:
            return 0.0
        return max(0.0, consumed / audio_mod.SAMPLING_RATE - voiced_until)

    def _maybe_cached_clause_emit(self) -> Translated | None:
        if not self.settings["clause_emit"] or self._early_emitted_src or not self.last_draft_text:
            return None
        tr = self.parts["transcription"]
        confirmed_str = (getattr(tr, "confirmed", "") or "").strip()
        pending_str = (getattr(tr, "pending", "") or "").strip()
        cand_words = (f"{confirmed_str} {pending_str}".strip()).split()
        cut = find_safe_clause_cut(cand_words, self.settings["clause_min_words"], self._clause_emitted_words)
        if cut <= 0:
            return None
        clause_src = " ".join(cand_words[:cut])
        confirmed_len = len(confirmed_str.split()) if confirmed_str else 0
        step = getattr(tr, "decode_step", 0)
        stable = cut <= confirmed_len or (clause_src == self._seen_clause_src and step != self._seen_clause_step)
        if not stable:
            return None
        open_src = turns.without_needless_spaces(clause_src)
        if not open_src or open_src != self.last_src or has_unstable_number_tail(open_src):
            return None
        if self.settings["min_confidence"] is not None and self._is_doubtful(
            open_src, tr.open_confidence(), self.said_so_far
        ):
            return None
        if getattr(tr, "settings", {}).get("split_language_turns", False) and self._has_language_turn(tr, clause_src):
            return None
        src_lang = self._open_language(clause_src) or self.last_draft_lang
        if src_lang and self.settings["newcomer_confidence"] is not None and src_lang not in self.met_languages:
            return None
        if self.settings["unclear_confidence"] is not None and self._is_unclear(tr.open_confidence()):
            return None
        target = langs.pick_target(
            src_lang, lang=self.own_lang or "", target_lang=self.target_lang
        )
        if not target or (src_lang and src_lang == target):
            return None
        draft_tokens = self.last_draft_text.split()
        force_prefix = self.settings["force_prefix"]
        new_tokens = draft_tokens if force_prefix else align_unspoken_suffix(self.spoken_tokens, draft_tokens)
        if turns.word_count(" ".join(new_tokens)) < 2:
            return None
        self.spoken_tokens.extend(new_tokens)
        self.drafts = []
        self.last_draft_text = ""
        self._sent_ready = None
        self._sent_src = ""
        self._clause_emitted_words = max(self._clause_emitted_words, cut)
        fed = getattr(tr, "fed_samples", 0)
        now = timing.elapsed()
        return Translated(
            original="",
            translation=" ".join(new_tokens),
            language=src_lang or self.last_draft_lang,
            target_lang=target,
            commit_reason="lcp",
            decision_audio_sec=round(fed / audio_mod.SAMPLING_RATE, 3),
            committed_elapsed_sec=round(now or 0.0, 4),
            translated_elapsed_sec=now,
        )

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
        if self._sent_ready is not None and same_utterance(self._sent_ready[0], ready_src):
            _, text, lang, target, done_elapsed = self._sent_ready
        elif same_utterance(self.last_src, ready_src) and self.last_draft_text:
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
            if turns.word_count(" ".join(new_tokens)) >= 2:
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
        if out is not None:
            self._sent_ready = None
            self._sent_src = ""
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
