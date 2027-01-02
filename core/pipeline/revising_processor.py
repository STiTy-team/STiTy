import asyncio
import dataclasses
import inspect
import time
from collections.abc import Coroutine

from core.components.registry import Partial, Transcribed, Translated
from core.components.translation.number_check import check_numbers, with_digits
from core.utils import logging, timing, turns

from . import stages
from .base import Processor
from .commit_controller import (
    SENTENCE_END,
    VAD_EARLY_SILENCE_SEC,
    CommitController,
    align_unspoken_suffix,
    draft_source,
    find_safe_clause_cut,
    same_utterance,
    share_words,
)
from .memory import ConversationMemory
from .quality_gate import (
    MIN_WORDS_OUTSIDE_LOOP,
    QualityGate,
    is_looping,
    outside_loops,
)

DRAFT_PATIENCE_SEC = 4.0

log = logging.getLogger(__name__)

DEFAULTS = {
    "agree_k": 2,
    "mask_k": 2,
    "min_src_words": 4,
    "src_step_words": 2,
    "min_emit_words": 2,
    "clause_snap": False,
    "force_prefix": False,
    "tail_mask": False,
    "max_wait_words": 0,
    "draft_pending": False,
    "head_start": False,
    "sentence_slot": False,
    "early_speak": False,
    "clause_emit": False,
    "clause_min_words": 4,
    "guard_ko_numbers": False,
    "min_confidence": None,
    "newcomer_confidence": None,
    "unclear_confidence": None,
    "translate_mixed": False,
    "context_with_translations": False,
    "context_with_speakers": False,
    "stream_drafts": False,
    "number_check": False,
}
NUMBER_RETRY_SEC = 1.5
NUMBER_TRIES = 2


class RevisingTranslationProcessor(Processor):
    _drafting: tuple[str, asyncio.Task] | None = None

    def start(self, *, languages: list[str], target_lang: str = "") -> None:
        super().start(languages=languages, target_lang=target_lang)
        self.cfg_settings = {**DEFAULTS, **self.settings}
        self.target_lang = target_lang
        self._emit = None
        self.gate = QualityGate(
            min_confidence=self.cfg_settings["min_confidence"],
            newcomer_confidence=self.cfg_settings["newcomer_confidence"],
            unclear_confidence=self.cfg_settings["unclear_confidence"],
        )
        self.memory = ConversationMemory()
        self.memory.reset(languages=languages, target_lang=target_lang)
        self.controller = CommitController(self.cfg_settings)
        self.after_song = False

    def set_languages(self, languages: list[str]) -> None:
        super().set_languages(languages)
        self.memory.set_languages(languages, self.target_lang)

    def set_emitter(self, emit) -> None:
        self._emit = emit

    def accepts(self, item) -> bool:
        return isinstance(item, (Partial, Transcribed))

    async def process(self, item) -> list:
        if isinstance(item, Partial):
            return await self._process_partial(item)
        if isinstance(item, Transcribed):
            translated = await self._process_transcribed(item)
            return [dataclasses.replace(translated, language=item.language or translated.language)]
        return []

    def skip(self, item) -> None:
        if isinstance(item, Transcribed):
            self._note_song(item)
            self.memory.remember(item, item.original, self.gate)
            self.controller.reset()
        elif isinstance(item, Partial) and not item.text.strip():
            self.controller.reset()

    def overtake(self, item) -> None:
        if self._drafting is None or not isinstance(item, Transcribed) or item.commit_reason == "overlap":
            return
        source, draft = self._drafting
        if not same_utterance(source, item.original):
            draft.cancel()

    def _note_song(self, item: Transcribed) -> None:
        if item.commit_reason != "overlap":
            self.after_song = self.gate.is_sung(item.singing)

    def forget_line(self) -> None:
        self.controller.reset()

    def forget_draft(self) -> None:
        self.controller.forget_draft()
        if self._drafting is not None:
            self._drafting[1].cancel()

    def _min_commit_words(self) -> int:
        cut_at = self.cfg_settings.get("min_commit_words")
        if cut_at is not None:
            return int(cut_at)
        if self.cfg_settings["head_start"] or self.cfg_settings["sentence_slot"]:
            return min(self.cfg_settings["min_src_words"], 2)
        return self.cfg_settings["min_src_words"]

    def _try_early_speak(
        self,
        item: Partial,
        confirmed: str,
        open_src: str,
        provisional_tail: str,
        lang: str,
        now: float,
    ) -> Translated | None:
        if not self.cfg_settings["early_speak"] or self.controller.early_emitted_src or self.controller.held:
            return None
        ready_end = item.ready_end.strip()
        if not ready_end and item.ready_end_eol.strip() and item.vad_silence_sec >= VAD_EARLY_SILENCE_SEC:
            ready_end = item.ready_end_eol.strip()
        if not ready_end:
            return None
        ready_words = (
            f"{confirmed}{ready_end}"
            if confirmed and ready_end[0] in ".?!。？！"
            else f"{confirmed} {ready_end}".strip()
        )
        ready_src = turns.without_needless_spaces(ready_words)
        if not same_utterance(ready_src, open_src) or not provisional_tail:
            return None
        toks = provisional_tail.split()
        self.controller.spoken_tokens.extend(toks)
        self.controller.early_emitted_src = ready_src
        self.controller.last_draft_text = ""
        self.controller.drafts = []
        return Translated(
            original="",
            translation=" ".join(toks),
            language=lang,
            target_lang=self.target_lang,
            commit_reason="early",
            decision_audio_sec=0.0,
            committed_elapsed_sec=now,
            translated_elapsed_sec=now,
            speaker=item.speaker,
        )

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
        if self.controller.early_emitted_src:
            return []
        if self.gate.is_doubtful(item.text, item.confidence, self.memory.said_so_far):
            return []
        if self.gate.is_unclear(item.confidence):
            return []
        if item.mixes_languages or self.gate.is_newcomer(item.language, self.memory.met_languages):
            return []
        confirmed = item.confirmed.strip()
        pending = item.pending.strip()
        min_commit = self._min_commit_words()
        words_src = (
            draft_source(confirmed, pending, min_commit)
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
                step_ok = item.decode_step == 0 or item.decode_step != self.controller.seen_clause_step
                if cut <= confirmed_len or (clause_src == self.controller.seen_clause_src and step_ok):
                    words_src = clause_src
                    clause_cut = cut
                elif clause_src != self.controller.seen_clause_src:
                    self.controller.seen_clause_src = clause_src
                    self.controller.seen_clause_step = item.decode_step
        open_src = turns.without_needless_spaces(words_src)
        n_words = turns.word_count(open_src)
        if not open_src:
            return []
        now = round(timing.elapsed() or 0.0, 4)
        if open_src == self.controller.last_src:
            lang = item.language or self.controller.last_draft_lang
            if (
                clause_cut > self.controller.clause_emitted_words
                and self.controller.last_draft_text
            ):
                new_tokens = self.controller.emit_cached_clause(
                    open_src, clause_cut, target_lang=self.target_lang
                )
                if new_tokens:
                    return [
                        Translated(
                            original="",
                            translation=" ".join(new_tokens),
                            language=lang,
                            target_lang=self.target_lang,
                            commit_reason="lcp",
                            decision_audio_sec=0.0,
                            committed_elapsed_sec=now,
                            translated_elapsed_sec=now,
                            speaker=item.speaker,
                        ),
                        Partial(
                            text=item.text,
                            language=lang,
                            seq=item.seq,
                            translation="",
                            committed_translation=" ".join(self.controller.spoken_tokens),
                            target_lang=self.target_lang,
                        ),
                    ]
            early = self._try_early_speak(
                item,
                confirmed,
                open_src,
                self.controller.last_draft_text,
                lang,
                now,
            )
            if early is not None:
                return [
                    early,
                    Partial(
                        text=item.text,
                        language=early.language,
                        seq=item.seq,
                        translation="",
                        committed_translation=" ".join(self.controller.spoken_tokens),
                        target_lang=self.target_lang,
                    ),
                ]
            return []
        short_sentence = (
            (self.cfg_settings["head_start"] or self.cfg_settings["sentence_slot"])
            and bool(SENTENCE_END.search(open_src))
            and n_words >= max(min_commit, 1)
        )
        if not clause_cut and not short_sentence and n_words < self.cfg_settings["min_src_words"]:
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
        kw: dict = {"prefix": prefix} if prefix else {}
        emit = getattr(self, "_emit", None)
        stream_done = False
        emitted_stream = False
        stream_lang = item.language or self.controller.last_draft_lang
        committed_str = " ".join(self.controller.spoken_tokens)
        if (
            self.cfg_settings.get("stream_drafts")
            and emit is not None
            and "on_delta" in inspect.signature(translator.translate).parameters
        ):
            last_sent_at = 0.0
            last_sent_text = ""
            spoken_snapshot = list(self.controller.spoken_tokens)

            def on_delta(partial_text: str) -> None:
                nonlocal last_sent_at, last_sent_text, emitted_stream
                if stream_done:
                    return
                text_out = partial_text.strip()
                if not force_prefix and spoken_snapshot and text_out:
                    text_out = " ".join(align_unspoken_suffix(spoken_snapshot, text_out.split()))
                if not text_out or text_out == last_sent_text:
                    return
                now_mono = time.monotonic()
                if last_sent_at > 0.0 and (now_mono - last_sent_at) < 0.04:
                    return
                last_sent_at = now_mono
                last_sent_text = text_out
                emitted_stream = True
                emit(
                    Partial(
                        text=item.text,
                        language=stream_lang,
                        seq=item.seq,
                        translation=text_out,
                        committed_translation=committed_str,
                        target_lang=self.target_lang,
                    )
                )

            kw["on_delta"] = on_delta
        context = self.memory.context_snapshot(
            with_translations=self.cfg_settings["context_with_translations"],
            with_speakers=self.cfg_settings["context_with_speakers"],
        )
        try:
            draft = await self._unless_overtaken(
                open_src, self._draft(translator, open_src, item.language, context, kw)
            )
        except Exception:
            draft = None
        finally:
            stream_done = True
        if draft is None:
            if not emitted_stream:
                return []
            return [
                Partial(
                    text=item.text,
                    language=stream_lang,
                    seq=item.seq,
                    translation=self.controller.last_draft_text,
                    committed_translation=committed_str,
                    target_lang=self.target_lang,
                )
            ]
        draft_text, detected, numbers_kept = draft
        lang = item.language or detected or ""
        new_tokens, provisional_tail = self.controller.evaluate_draft(
            open_src,
            n_words,
            draft_text,
            lang,
            clause_cut=clause_cut,
            hold=not numbers_kept or self.after_song,
            target_lang=self.target_lang,
        )
        out: list = []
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
                    speaker=item.speaker,
                )
            )
        else:
            early = self._try_early_speak(item, confirmed, open_src, provisional_tail, lang, now)
            if early is not None:
                provisional_tail = ""
                out.append(early)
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

    async def _draft(
        self, translator, source: str, language: str, context: list[str], kw: dict
    ) -> tuple[str, str, bool] | None:
        text, detected = await asyncio.wait_for(
            translator.translate(source, self.target_lang, language or None, context=context, **kw),
            DRAFT_PATIENCE_SEC,
        )
        if not text.strip() or (not language and detected == self.target_lang):
            return None
        text, numbers_kept = await self._keep_numbers(
            source, text, language, self.controller.spoken_tokens, context, self.controller.tried_numbers
        )
        return text, detected, numbers_kept

    async def _unless_overtaken(self, source: str, work: Coroutine) -> tuple[str, str, bool] | None:
        task = asyncio.create_task(work)
        self._drafting = (source, task)
        try:
            await asyncio.wait({task})
        finally:
            self._drafting = None
            task.cancel()
        return None if task.cancelled() else task.result()

    @staticmethod
    def _missing_numbers(source: str, translation: str) -> tuple[float, ...]:
        try:
            return check_numbers(source, translation).missing
        except Exception:
            log.exception("[NUMBER-CHECK] skipped a line")
            return ()

    async def _keep_numbers(
        self,
        source: str,
        draft: str,
        language: str,
        spoken: list[str],
        context: list[str],
        tried: dict[float, set[str]],
    ) -> tuple[str, bool]:
        already = " ".join(spoken)
        if (
            not self.cfg_settings["number_check"]
            or language == self.target_lang
            or not draft.strip()
        ):
            return draft, True
        missing = self._missing_numbers(source, f"{already} {draft}")
        given_up = [source in tried.get(v, ()) or len(tried.get(v, ())) >= NUMBER_TRIES for v in missing]
        if all(given_up):
            return draft, True
        for value in missing:
            tried.setdefault(value, set()).add(source)
        kw = {"prefix": already} if self.cfg_settings["force_prefix"] and already else {}
        try:
            reply, _ = await asyncio.wait_for(
                self.parts["translation"].translate(
                    with_digits(source), self.target_lang, language or None, context=context, **kw
                ),
                NUMBER_RETRY_SEC,
            )
        except Exception as e:
            log.warning("[NUMBER-CHECK] second try failed: %r", e)
            reply = ""
        reply = reply.strip()
        unspoken = reply if self.cfg_settings["force_prefix"] else " ".join(align_unspoken_suffix(spoken, reply.split()))
        if unspoken and not self._missing_numbers(source, f"{already} {unspoken}"):
            log.info("[NUMBER-CHECK] repaired a %s line", language)
            return reply, True
        log.info("[NUMBER-CHECK] could not repair a %s line", language)
        return draft, False

    async def _final_numbers(
        self,
        item: Transcribed,
        translated: Translated,
        spoken: list[str],
        context: list[str],
        tried: dict[float, set[str]],
    ) -> Translated:
        text, _ = await self._keep_numbers(
            item.original, translated.translation, item.language, spoken, context, tried
        )
        if text == translated.translation:
            return translated
        if spoken and not self.cfg_settings["force_prefix"]:
            text = " ".join(align_unspoken_suffix(spoken, text.split()))
        return dataclasses.replace(translated, translation=text, translated_elapsed_sec=timing.elapsed())

    async def _process_transcribed(self, item: Transcribed) -> Translated:
        self._note_song(item)
        if item.commit_reason == "overlap":
            context = self.memory.context_snapshot(
                with_translations=self.cfg_settings["context_with_translations"],
                with_speakers=self.cfg_settings["context_with_speakers"],
            )
            self.memory.remember(item, item.original, self.gate)
            if self.cfg_settings["translate_mixed"] and item.language == self.target_lang and turns.has_foreign_words(item.original, self.target_lang):
                item = dataclasses.replace(item, language="")
            translated = await stages.translate(
                self.parts, item, target_lang=self.target_lang, context=context
            )
            translated = await self._final_numbers(item, translated, [], context, {})
            self.memory.record_translation(item.original, translated.translation)
            return translated
        if self.controller.spoken_tokens and not share_words(self.controller.last_src, item.original):
            self.controller.reset()
        spoken = list(self.controller.spoken_tokens)
        tried = dict(self.controller.tried_numbers)
        action = self.controller.reconcile_early_commit(item.original)
        last_src = self.controller.last_src
        last_draft = self.controller.last_draft_text
        last_lang = self.controller.last_draft_lang
        source_context = self.memory.context_snapshot()
        context = self.memory.context_snapshot(
            with_translations=self.cfg_settings["context_with_translations"],
            with_speakers=self.cfg_settings["context_with_speakers"],
        )
        self.memory.remember(item, item.original, self.gate)
        self.controller.reset()
        shows_unproven = self.cfg_settings["unclear_confidence"] is not None and self.gate.is_unproven(
            item, self.memory.met_languages, self.memory.home_languages
        )
        unclear = not spoken and (
            self.gate.is_unclear(item.confidence) or shows_unproven or self.gate.is_sung(item.singing)
        )
        if not spoken and self.cfg_settings["min_confidence"] is not None and is_looping(item.original):
            rest = outside_loops(item.original)
            if turns.word_count(rest) >= MIN_WORDS_OUTSIDE_LOOP:
                item = dataclasses.replace(item, original=rest)
        if not spoken and (
            self.gate.is_doubtful(item.original, item.confidence, source_context)
            or (
                self.cfg_settings["unclear_confidence"] is None
                and self.gate.is_unproven(item, self.memory.met_languages, self.memory.home_languages)
            )
        ):
            return dataclasses.replace(
                stages.untranslated(item, self.target_lang),
                unclear=self.cfg_settings["unclear_confidence"] is not None,
            )
        if action in ("skip_exact", "skip_close") and item.language != self.target_lang:
            self.memory.record_translation(item.original, " ".join(spoken))
            return Translated(
                original=item.original,
                translation="",
                language=item.language or last_lang,
                target_lang=self.target_lang,
                commit_reason=item.commit_reason,
                decision_audio_sec=item.decision_audio_sec,
                committed_elapsed_sec=item.committed_elapsed_sec,
                translated_elapsed_sec=timing.elapsed(),
                speaker=item.speaker,
            )
        if self.cfg_settings["translate_mixed"] and item.language == self.target_lang and turns.has_foreign_words(item.original, self.target_lang):
            item = dataclasses.replace(item, language="")
        use_prefix = self.cfg_settings["force_prefix"] and bool(spoken)
        if item.original.strip() and same_utterance(item.original, last_src) and last_draft is not None and item.language != self.target_lang:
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
                speaker=item.speaker,
            )
            res = await self._final_numbers(item, res, spoken, context, tried)
            self.memory.record_translation(item.original, " ".join([*spoken, res.translation]).strip())
            return dataclasses.replace(res, unclear=True) if unclear and res.translation else res
        translator = self.parts.get("translation")
        if use_prefix and translator is not None and self.target_lang and item.language != self.target_lang:
            prefix_kw: dict = {"context": context, "prefix": " ".join(spoken)}
            if "raise_on_error" in inspect.signature(translator.translate).parameters:
                prefix_kw["raise_on_error"] = True
            cont, detected = await translator.translate(
                item.original,
                self.target_lang,
                item.language or None,
                **prefix_kw,
            )
            res = Translated(
                original=item.original,
                translation=cont.strip(),
                language=item.language or detected or "",
                target_lang=self.target_lang,
                commit_reason=item.commit_reason,
                decision_audio_sec=item.decision_audio_sec,
                committed_elapsed_sec=item.committed_elapsed_sec,
                translated_elapsed_sec=timing.elapsed(),
                speaker=item.speaker,
            )
            res = await self._final_numbers(item, res, spoken, context, tried)
            self.memory.record_translation(item.original, " ".join([*spoken, res.translation]).strip())
            return res
        translated = await stages.translate(
            self.parts, item, target_lang=self.target_lang, context=context
        )
        if spoken and translated.target_lang == self.target_lang:
            suffix = align_unspoken_suffix(spoken, translated.translation.split())
            translated = dataclasses.replace(translated, translation=" ".join(suffix))
        translated = await self._final_numbers(item, translated, spoken, context, tried)
        self.memory.record_translation(item.original, " ".join([*spoken, translated.translation]).strip())
        return dataclasses.replace(translated, unclear=True) if unclear and translated.translation else translated
