import asyncio
import dataclasses
import unittest
from unittest.mock import patch

from core.components.registry import Draft, Partial, Transcribed, Translated
from core.errors import ConfigError
from core.pipeline.commit_controller import (
    CommitController,
    align_unspoken_suffix,
    find_safe_clause_cut,
    has_unstable_number_tail,
    lcp_length,
    next_commit_tokens,
    same_utterance,
    share_words,
)
from core.pipeline.quality_gate import QualityGate, is_looping, outside_loops
from core.pipeline.revise import RevisingCascadePipeline
from core.pipeline.revising_processor import RevisingTranslationProcessor

CHUNK = b"\x00" * 32000


class PureReviseLogicTest(unittest.TestCase):
    def test_looping_needs_four_repeats_so_real_stutters_pass(self):
        self.assertTrue(is_looping("I don't know. I don't know. I don't know. I don't know."))
        self.assertFalse(is_looping("No, no, no, no."))
        self.assertFalse(is_looping("아, 뜨거, 뜨거, 뜨거."))
        self.assertFalse(is_looping("아니요, 아니요. 식당에서는 그냥 그렇게 불러요."))

    def test_lcp_ignores_edge_punctuation_and_case(self):
        self.assertEqual(
            lcp_length([["So,", "if", "we", "push", "it"], ["so", "if", "we", "delay", "it"]]),
            3,
        )

    def test_next_commit_respects_agree_k_mask_k_and_min_emit(self):
        d1 = ["So", "if", "we", "push", "the", "launch"]
        d2 = ["So", "if", "we", "push", "the", "launch", "tomorrow"]
        self.assertEqual(next_commit_tokens([d1], [], agree_k=2, mask_k=2, min_emit=2), [])
        self.assertEqual(
            next_commit_tokens([d1, d2], [], agree_k=2, mask_k=2, min_emit=2),
            ["So", "if", "we", "push"],
        )
        self.assertEqual(
            next_commit_tokens([d1, d2], ["So", "if", "we", "push"], agree_k=2, mask_k=2, min_emit=2),
            [],
        )

    def test_next_commit_holds_back_if_spoken_prefix_diverged(self):
        d1 = ["So", "if", "we", "delay", "the", "launch", "now"]
        d2 = ["So", "if", "we", "delay", "the", "launch", "tomorrow"]
        self.assertEqual(
            next_commit_tokens([d1, d2], ["So", "if", "we", "push"], agree_k=2, mask_k=2, min_emit=1),
            [],
        )

    def test_clause_snap_commits_only_to_last_clause_boundary(self):
        d1 = ["And", "just", "then,", "the", "aunt", "was", "the", "sister", "of", "my"]
        d2 = ["And", "just", "then,", "the", "aunt", "was", "the", "sister", "of", "my", "mother"]
        self.assertEqual(
            next_commit_tokens([d1, d2], [], agree_k=2, mask_k=2, min_emit=2, clause_snap=True),
            ["And", "just", "then,"],
        )
        d3 = ["I", "think", "we", "should", "go", "to", "the", "store"]
        d4 = ["I", "think", "we", "should", "go", "to", "the", "store", "now"]
        self.assertEqual(
            next_commit_tokens([d3, d4], [], agree_k=2, mask_k=2, min_emit=2, clause_snap=True),
            [],
        )

    def test_tail_mask_protects_latest_tail_not_agreed_clause_end(self):
        d1 = ["이전에", "당신과", "이야기했었는데,", "당신이", "말했잖아요"]
        d2 = ["이전에", "당신과", "이야기했었는데,", "경험이", "있다고", "하셨죠"]
        self.assertEqual(
            next_commit_tokens([d1, d2], [], agree_k=2, mask_k=2, min_emit=3, clause_snap=True, tail_mask=False),
            [],
        )
        self.assertEqual(
            next_commit_tokens([d1, d2], [], agree_k=2, mask_k=2, min_emit=3, clause_snap=True, tail_mask=True),
            ["이전에", "당신과", "이야기했었는데,"],
        )
        d3 = ["이전에", "당신과", "이야기했었는데,", "경험이"]
        self.assertEqual(
            next_commit_tokens([d1, d3], [], agree_k=2, mask_k=2, min_emit=3, clause_snap=True, tail_mask=True),
            [],
        )

    def test_max_wait_words_breaks_unpunctuated_monologues_without_dangling_tail(self):
        d1 = ["I", "thought", "it", "was", "really", "difficult", "to", "express", "things", "like"]
        d2 = ["I", "thought", "it", "was", "really", "difficult", "to", "express", "things", "like", "movements", "here"]
        self.assertEqual(
            next_commit_tokens([d1, d2], [], agree_k=2, mask_k=2, min_emit=3, clause_snap=True, tail_mask=True, max_wait_words=0),
            [],
        )
        self.assertEqual(
            next_commit_tokens([d1, d2], [], agree_k=2, mask_k=2, min_emit=3, clause_snap=True, tail_mask=True, max_wait_words=8),
            ["I", "thought", "it", "was", "really", "difficult", "to", "express", "things"],
        )

    def test_align_unspoken_suffix_exact_and_revised(self):
        self.assertEqual(
            align_unspoken_suffix(["So", "if", "we"], ["So,", "if", "we", "push", "it."]),
            ["push", "it."],
        )
        self.assertEqual(
            align_unspoken_suffix(
                ["So", "if", "we", "delay", "the"],
                ["So", "if", "we", "push", "the", "launch", "now."],
            ),
            ["push", "the", "launch", "now."],
        )
        self.assertEqual(
            align_unspoken_suffix(
                ["But", "now", "I", "searched", "from", "there."],
                ["But", "now", "I", "searched", "for", "useful", "tips"] + ["word"] * 30 + ["there", "he", "said."],
            )[:3],
            ["for", "useful", "tips"],
        )
        self.assertEqual(
            align_unspoken_suffix(
                ["저는", "우리가", "출시를"],
                ["저는", "우리가", "출시를", "다음", "주로", "미뤄야", "해요."],
            ),
            ["다음", "주로", "미뤄야", "해요."],
        )

    def test_gram1_rejects_ellipsis_and_filler_pieces_and_softens_unfinished_period(self):
        from core.pipeline.commit_controller import soften_unfinished_period

        # Ellipsis / em-dash are not clause ends
        d1 = ["Cantonese,", "just", "a", "few...", "words", "I", "can", "say"]
        d2 = ["Cantonese,", "just", "a", "few...", "words", "I", "can", "say", "now"]
        self.assertEqual(
            next_commit_tokens([d1, d2], [], agree_k=2, mask_k=2, min_emit=3, clause_snap=True),
            [],
        )
        # Filler-only pieces are held
        f1 = ["Yeah", "yeah", "yeah.", "For", "Cantonese"]
        f2 = ["Yeah", "yeah", "yeah.", "For", "Cantonese", "I"]
        self.assertEqual(
            next_commit_tokens([f1, f2], [], agree_k=2, mask_k=2, min_emit=3, clause_snap=True),
            [],
        )
        # Premature full stop on unfinished source becomes comma; abbreviations and finished sentences stay
        self.assertEqual(
            soften_unfinished_period(["I", "learned", "Korean."], "한국어 배우고 있는데", "en"),
            ["I", "learned", "Korean,"],
        )
        self.assertEqual(
            soften_unfinished_period(["I", "learned", "Korean."], "한국어 배웠어요.", "en"),
            ["I", "learned", "Korean."],
        )
        self.assertEqual(
            soften_unfinished_period(["Call", "Dr."], "의사 선생님", "en"),
            ["Call", "Dr."],
        )


class _Recognizer:
    """Hands out one list of records per chunk; a tuple is (confirmed words, pending words)."""

    def __init__(self, chunks, at_the_end=()):
        self.chunks = list(chunks)
        self.at_the_end = list(at_the_end)
        self.seq = 0

    def start(self, **_):
        pass

    async def transcribe(self, audio):
        return [self._open(x) if isinstance(x, tuple) else x for x in (self.chunks.pop(0) if self.chunks else ())]

    async def finish(self):
        return self.at_the_end

    async def close(self):
        pass

    def _open(self, words):
        self.seq += 1
        confirmed, pending = words
        return Partial(f"{confirmed} {pending}".strip(), "ko", self.seq, confirmed=confirmed, pending=pending, decode_step=self.seq)


class _Translator:
    """Answers from `replies`, by (text, already spoken) or by text, and by `MT:text` without them."""

    def __init__(self, replies=None, delay=0.0):
        self.replies = replies
        self.delay = delay
        self.calls = []
        self.contexts = []

    def start(self, **_):
        pass

    async def close(self):
        pass

    async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
        self.calls.append((text, prefix))
        self.contexts.append(list(context or ()))
        await asyncio.sleep(self.delay)
        if self.replies is None:
            return f"MT:{text}", source_lang or "ko"
        reply = self.replies.get((text, prefix))
        return self.replies[text] if reply is None else reply, source_lang or "ko"


def line(text, language="ko", reason="dot", confidence=None, at=1.0, **more):
    return Transcribed(text, language, reason, at, at, confidence, **more)


def talk(chunks, translator, *, target="en", own=None, between=0.002, at_the_end=(), **settings):
    """What the pipeline gave back: one list per chunk, and one for the end."""

    async def run():
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate(settings),
            parts={"transcription": _Recognizer(chunks, at_the_end), "translation": translator},
            cfg=None,
        )
        pipe.start(languages=["ko", "en"], target_lang=target, own_lang=own)
        out = []
        for _ in chunks:
            out.append(await pipe.listen(CHUNK))
            await asyncio.sleep(between)
        out.append(await pipe.finish())
        await pipe.close()
        return out

    return asyncio.run(run())


def said(out):
    return [x for made in out for x in made if isinstance(x, Translated)]


class DriverTest(unittest.TestCase):
    def test_the_start_of_a_line_is_spoken_early_and_only_the_rest_at_its_end(self):
        s1 = "만약 우리가 출시를 다음"
        s2 = "만약 우리가 출시를 다음 주로 미루면"
        s3 = "만약 우리가 출시를 다음 주로 미루면 괜찮을까요?"
        mt = _Translator(
            {
                s1: "If we push the launch next",
                s2: "If we push the launch to next week",
                s3: "If we push the launch to next week, is that okay?",
            }
        )
        first, rest = said(talk([[(s1, "")], [(s2, "")], [line(s3, at=3.0)]], mt))
        self.assertEqual((first.commit_reason, first.translation), ("lcp", "If we push"))
        self.assertEqual(rest.translation, "the launch to next week, is that okay?")

    def test_a_piece_carries_the_sound_it_was_decided_on_and_when_it_appeared(self):
        with patch("core.pipeline.revise.timing.elapsed", side_effect=range(100)):
            first, rest = said(
                talk([[("하나 둘 셋 넷", "")], [("하나 둘 셋 넷 다섯", "")], [line("하나 둘 셋 넷 다섯 여섯.", at=2.5)]], _Translator({
                    "하나 둘 셋 넷": "a b c d", "하나 둘 셋 넷 다섯": "a b c d e", "하나 둘 셋 넷 다섯 여섯.": "a b c d e f.",
                }), src_step_words=1)
            )
        self.assertEqual(first.decision_audio_sec, 2.0)
        self.assertLess(first.committed_elapsed_sec, first.translated_elapsed_sec)
        self.assertLess(first.translated_elapsed_sec, rest.translated_elapsed_sec)
        self.assertEqual((rest.decision_audio_sec, rest.committed_elapsed_sec), (2.5, 2.5))

    def test_drafts_are_recorded_apart_from_the_recognizer_s_partials(self):
        out = talk([[("만약 우리가 출시를 다음", "")], []], _Translator())
        made = [x for some in out for x in some]
        self.assertEqual([type(x) for x in made], [Partial, Draft])
        self.assertEqual((made[1].translation, made[1].decision_audio_sec), ("MT:만약 우리가 출시를 다음", 1.0))

    def test_listening_goes_on_while_a_draft_is_awaited_and_order_is_kept(self):
        s1 = "그리고 마침 이모가 폴란드에서"
        s2 = f"{s1} 한국어 선생님을"
        s3 = f"{s2} 하고 계셨어요."
        gate = asyncio.Event()

        class Slow(_Translator):
            async def translate(self, text, *args, **kw):
                if text == s1:
                    await gate.wait()
                elif text == s3:
                    gate.set()
                return await super().translate(text, *args, **kw)

        mt = Slow(
            {
                (s1, ""): "And just then, my aunt in Poland",
                (s2, ""): "And just then, my aunt in Poland was a Korean teacher",
                (s3, "And just then,"): "my aunt worked as a Korean teacher in Poland.",
            }
        )

        class Recognizer(_Recognizer):
            async def transcribe(self, audio):
                if len(self.chunks) == 2:
                    gate.set()
                return await super().transcribe(audio)

        with patch(f"{__name__}._Recognizer", Recognizer):
            out = talk(
                [[(s1, "")], [(s2, "")], [], [], [line(s3)]], mt,
                min_emit_words=3, clause_snap=True, force_prefix=True, tail_mask=True,
            )
        self.assertEqual(said(out[:2]), [])
        self.assertEqual([(x.commit_reason, x.translation) for x in said(out)], [("lcp", "And just then,"), ("dot", "my aunt worked as a Korean teacher in Poland.")])
        self.assertEqual(mt.calls[-1], (s3, "And just then,"))

    def test_slow_lines_neither_block_listening_nor_change_places(self):
        mt = _Translator(delay=0.05)
        out = talk([[line("첫 문장입니다.")], [line("둘째 문장입니다.")]], mt)
        self.assertEqual(said(out[:2]), [])
        self.assertEqual([x.translation for x in said(out)], ["MT:첫 문장입니다.", "MT:둘째 문장입니다."])

    def test_open_words_that_newer_words_replaced_are_not_drafted(self):
        mt = _Translator(delay=0.02)
        talk([[("하나 둘 셋 넷", "")], [("하나 둘 셋 넷 다섯 여섯", "")], [("하나 둘 셋 넷 다섯 여섯 일곱 여덟", "")]], mt)
        self.assertEqual([text for text, _ in mt.calls], ["하나 둘 셋 넷", "하나 둘 셋 넷 다섯 여섯 일곱 여덟"])

    def test_a_ready_translation_appears_when_it_is_cut_and_not_when_the_next_sound_comes(self):
        whole = "오늘 저녁에 친구들과 맛있는 고기를 먹었어요."
        mt = _Translator({whole: "We ate delicious meat with friends tonight."})
        clock = []
        with patch("core.pipeline.revise.timing.elapsed", side_effect=lambda: len(clock)):
            class Recognizer(_Recognizer):
                async def transcribe(self, audio):
                    clock.append(1)
                    return await super().transcribe(audio)

            with patch(f"{__name__}._Recognizer", Recognizer):
                out = talk([[(whole, "")], [line(whole)], [], []], mt, head_start=True)
        self.assertEqual([(x.translation, x.translated_elapsed_sec) for x in said(out)], [("We ate delicious meat with friends tonight.", 2)])
        self.assertEqual(len(mt.calls), 1)

    def test_the_last_line_is_waited_for(self):
        out = talk([[]], _Translator(delay=0.02), at_the_end=[line("끝입니다.", reason="finish")])
        self.assertEqual([x.translation for x in said(out)], ["MT:끝입니다."])

    def test_a_translator_that_breaks_stops_the_run(self):
        with self.assertRaises(KeyError):
            talk([[line("첫 문장입니다.")], []], _Translator({}))

    def test_two_people_each_read_their_own_language(self):
        out = talk([[line("안녕하세요.")], [line("Hello there.", "en")]], _Translator(), own="ko")
        self.assertEqual([(x.target_lang, x.translation) for x in said(out)], [("en", "MT:안녕하세요."), ("ko", "MT:Hello there.")])

    def test_settings_of_old_experiments_are_taken_with_a_warning(self):
        with self.assertLogs("core.pipeline.revise", "WARNING") as logged:
            settings = RevisingCascadePipeline.validate({"async_revise": True, "fast_harvest": False, "agree_k": 3})
        self.assertIn("async_revise, fast_harvest: no effect", logged.output[0])
        self.assertEqual(settings["agree_k"], 3)
        self.assertNotIn("async_revise", settings)
        with self.assertRaises(ConfigError):
            RevisingCascadePipeline.validate({"async_everything": True})


class OvertakenDraftTest(unittest.TestCase):
    OPEN = "내일 아침에 회사로 다시"
    LINE = "내일 아침에 회사로 다시 가야 해요."

    def play(self, drafted, line_, **settings):
        class Stuck(_Translator):
            given_up = 0

            async def translate(self, text, *args, on_delta=None, **kw):
                if not self.calls:
                    self.calls.append((text, ""))
                    if on_delta:
                        on_delta("Tomorrow mor")
                    try:
                        await asyncio.sleep(0.05)
                    except asyncio.CancelledError:
                        self.given_up += 1
                        raise
                    return "ready", "ko"
                return await super().translate(text, *args, **kw)

        mt = Stuck()
        out = talk([[(drafted, "")], [line_]], mt, **settings)
        return out, mt

    def test_a_finished_line_does_not_wait_for_a_draft_of_other_words(self):
        out, mt = self.play(self.OPEN, line(self.LINE))
        self.assertEqual([x.translation for x in said(out)], [f"MT:{self.LINE}"])
        self.assertEqual((mt.given_up, len(mt.calls)), (1, 2))

    def test_it_waits_for_a_draft_of_its_own_words(self):
        out, mt = self.play(self.LINE, line(self.LINE[:-1]))
        self.assertEqual([x.translation for x in said(out)], ["ready"])
        self.assertEqual((mt.given_up, len(mt.calls)), (0, 1))

    def test_speech_over_another_line_leaves_the_draft_of_that_line(self):
        _, mt = self.play(self.OPEN, line("같이 말한 줄.", reason="overlap"))
        self.assertEqual(mt.given_up, 0)

    def test_half_a_draft_does_not_stay_on_screen(self):
        out, _ = self.play(self.OPEN, line(self.LINE), stream_drafts=True)
        shown = [(type(x), x.translation) for made in out for x in made if isinstance(x, (Draft, Translated))]
        self.assertEqual(shown, [(Draft, "Tomorrow mor"), (Translated, f"MT:{self.LINE}")])

    def test_words_that_are_finished_already_are_not_drafted(self):
        mt = _Translator(delay=0.02)
        talk([[line("첫 문장입니다.")], [(self.OPEN, "")], [line(self.LINE)]], mt)
        self.assertEqual([text for text, _ in mt.calls], ["첫 문장입니다.", self.LINE])

    def test_the_second_try_for_a_lost_number_is_given_up_too(self):
        started = []

        class MT(_Translator):
            async def translate(self, text, *args, **kw):
                if "3" in text and "사람" not in text and started:
                    await asyncio.sleep(1)
                started.append(text)
                return ("We meet tomorrow" if "사람" not in text else "We meet 3 people."), "ko"

        out = talk([[("우리는 내일 3 시에", "")], [line("우리는 내일 3 시에 사람 만나요.")]], MT(), number_check=True, between=0.01)
        self.assertEqual([x.translation for x in said(out)], ["We meet 3 people."])

    def test_closing_passes_through_and_stops_the_request(self):
        async def run():
            stopped, asked = [], asyncio.Event()

            class Hanging(_Translator):
                async def translate(self, *_, **__):
                    asked.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        stopped.append(1)

            processor = RevisingTranslationProcessor({"translation": Hanging()})
            processor.start(languages=["ko", "en"], target_lang="en")
            work = asyncio.create_task(processor.process(Partial(self.OPEN, "ko", 1)))
            await asyncio.wait_for(asked.wait(), 1)
            work.cancel()
            await asyncio.wait({work})
            await asyncio.sleep(0)
            return work.cancelled(), stopped

        self.assertEqual(asyncio.run(run()), (True, [1]))


class LineRulesTest(unittest.TestCase):
    def test_words_that_vanish_leave_nothing_behind(self):
        gone = "시청해 주셔서 감사합니다 여러분"
        mt = _Translator({gone: "Thank you all for watching this", f"{gone} 정말로 많이": "Thank you all for watching this today", "안녕하세요.": "Hello."})
        out = talk([[(gone, "")], [(f"{gone} 정말로 많이", "")], [("", "")], [line("안녕하세요.")]], mt, force_prefix=True)
        self.assertEqual([x.translation for x in said(out)], ["Thank you all for", "Hello."])
        self.assertEqual(mt.calls[-1], ("안녕하세요.", ""))

    def test_a_loop_does_not_silence_the_sentence_after_it(self):
        gate = QualityGate(min_confidence=-0.5)
        stuck = ["Qu'est-ce que t'es confortable ?"] * 3
        self.assertTrue(gate.is_doubtful(stuck[0], -0.1, stuck))
        self.assertFalse(gate.is_doubtful("돼지고기를 못 먹어요.", -0.1, stuck))
        self.assertFalse(gate.is_doubtful("네.", -0.1, ["네."] * 3))

    def test_a_line_without_a_translation_because_of_doubt_is_marked_unclear(self):
        def last(**settings):
            lines = [[line("아이고.", confidence=-0.9)]]
            return said(talk(lines, _Translator(), min_confidence=-0.5, **settings))[-1]

        marked = last(unclear_confidence=-0.25)
        self.assertEqual((marked.translation, marked.unclear), ("", True))
        self.assertFalse(last().unclear)

    def test_a_doubtful_line_stays_silent_unless_it_was_already_begun(self):
        def final(confidence, *before):
            mt = _Translator({"아이고 이걸 어떻게 해": "Oh dear what now", "아이고 이걸 어떻게 해 정말 큰일": "Oh dear what now trouble", "아이고.": "Oh dear what now then."})
            return said(talk([*before, [line("아이고.", confidence=confidence)]], mt, min_confidence=-0.3))[-1]

        silent = final(-0.9)
        self.assertEqual((silent.translation, silent.original), ("", "아이고."))
        self.assertEqual(final(-0.1).translation, "Oh dear what now then.")
        begun = [[("아이고 이걸 어떻게 해", "")], [("아이고 이걸 어떻게 해 정말 큰일", "")]]
        self.assertTrue(final(-0.9, *begun).translation)

    def test_a_language_nobody_announced_must_arrive_in_a_confident_line(self):
        lines = [
            line("Non, elles ont...", "fr", confidence=-0.27),
            line("うん。", "ja", confidence=-0.01),
            line("뭐 먹었노? 아 너 먹었지.", "ko", confidence=-0.4),
            line("ヘブライ人家族はほとんど戸外で暮らしていました。", "ja", confidence=-0.05),
            line("うん。", "ja", confidence=-0.3),
        ]

        def spoken(**settings):
            return [bool(x.translation) for x in said(talk([lines], _Translator(), min_confidence=-0.5, **settings))]

        self.assertEqual(spoken(newcomer_confidence=-0.25), [False, False, True, True, True])
        self.assertEqual(spoken(), [True] * 5)

    def test_a_line_in_the_target_language_with_foreign_words_is_translated(self):
        def translation(text, lang="en", target="en", **settings):
            return said(talk([[line(text, lang)]], _Translator({text: "translated"}), target=target, **settings))[0].translation

        self.assertEqual(translation("영어로는 인풋 is king.", translate_mixed=True), "translated")
        self.assertEqual(translation("영어로는 인풋 is king."), "영어로는 인풋 is king.")
        self.assertEqual(translation("Input is king.", translate_mixed=True), "Input is king.")
        self.assertEqual(translation("Comprehensive Input을 알게 됐어요.", "ko", "ko", translate_mixed=True), "Comprehensive Input을 알게 됐어요.")

    def test_open_words_in_the_target_language_are_not_drafted(self):
        mt = _Translator()
        out = talk([[("인풋이 왕이다라는 멘트를 했어 영어로는 인풋", "")], [("인풋이 왕이다라는 멘트를 했어 영어로는 인풋 is king", "")]], mt, target="ko", force_prefix=True)
        self.assertEqual((said(out), mt.calls), ([], []))

    def test_the_translator_sees_earlier_lines_with_speaker_and_translation(self):
        lines = [[line("밥 먹었어요?", speaker="Speaker 2")], [line("아직이요.", speaker="Speaker 1")]]
        mt = _Translator({"밥 먹었어요?": "Have you eaten?", "아직이요.": "Not yet."})
        talk(lines, mt, context_with_translations=True, context_with_speakers=True)
        self.assertEqual(mt.contexts, [[], ["[S2 (ko): 밥 먹었어요? => Have you eaten?]"]])
        plain = _Translator({"밥 먹었어요?": "Have you eaten?", "아직이요.": "Not yet."})
        talk(lines, plain)
        self.assertEqual(plain.contexts, [[], ["밥 먹었어요?"]])

    def test_a_line_waits_for_the_translation_before_it_to_use_it_as_context(self):
        mt = _Translator(delay=0.02)
        talk([[line("첫 문장입니다.")], [line("둘째 문장입니다.")]], mt, context_with_translations=True)
        self.assertEqual(mt.contexts[1], ["첫 문장입니다. => MT:첫 문장입니다."])

    def test_what_was_spoken_is_given_to_the_translator_to_continue(self):
        s1 = "그리고 마침 이모가 폴란드에서"
        s2 = f"{s1} 한국어 선생님을"
        s3 = f"{s2} 하고 계셨어요."
        mt = _Translator(
            {
                (s1, ""): "And just then, my aunt in Poland",
                (s2, ""): "And just then, my aunt in Poland was a Korean teacher",
                (s3, "And just then,"): "my aunt worked as a Korean teacher in Poland.",
            }
        )
        out = talk([[(s1, "")], [(s2, "")], [line(s3)]], mt, min_emit_words=3, clause_snap=True, force_prefix=True)
        self.assertEqual([x.translation for x in said(out)], ["And just then,", "my aunt worked as a Korean teacher in Poland."])
        self.assertEqual(mt.calls[-1], (s3, "And just then,"))

    def test_a_piece_spoken_for_other_words_is_not_counted_to_a_line(self):
        begun = [[Partial(text, "en", 1, confirmed=text)] for text in ("Oh, oh, I'm good, I'm", "Oh, oh, I'm good, I'm good now")]
        mt = _Translator(
            {
                "Oh, oh, I'm good, I'm": "아 아 저는 괜찮아요 저는",
                "Oh, oh, I'm good, I'm good now": "아 아 저는 괜찮아요 저는 이제",
                "¿Estás bien?": "괜찮으세요?",
            }
        )
        piece, rest = said(talk([*begun, [line("¿Estás bien?", "es")]], mt, target="ko", force_prefix=True, src_step_words=1))
        self.assertEqual((piece.commit_reason, rest.translation), ("lcp", "괜찮으세요?"))
        self.assertEqual(mt.calls[-1], ("¿Estás bien?", ""))

    def test_speech_around_a_loop_is_still_translated(self):
        looped = "그 사장님, " * 5
        out = talk([[line(looped + "지금은 정말 잘 먹겠습니다.", confidence=-0.1)], [line(looped, confidence=-0.1)]], _Translator(), min_confidence=-0.5)
        self.assertEqual([(x.original, x.translation) for x in said(out)], [("지금은 정말 잘 먹겠습니다.", "MT:지금은 정말 잘 먹겠습니다."), (looped, "")])


class SharedWordsTest(unittest.TestCase):
    def test_one_common_word_is_enough_and_scripts_without_spaces_are_read_by_letter(self):
        self.assertTrue(share_words("Oh, I'm good.", "good, thanks"))
        self.assertFalse(share_words("Oh, I'm good.", "괜찮으세요?"))
        self.assertTrue(share_words("因为远离大陆", "远离大陆,哺乳动物"))
        self.assertFalse(share_words("음 음 음.", "うんうん。"))


class LoopRemovalTest(unittest.TestCase):
    def test_only_the_loop_is_removed(self):
        self.assertEqual(outside_loops("It's not in. " * 5), "")
        self.assertEqual(outside_loops("어, " + "그 사장님, " * 5 + "뭐라고요? 잘 먹겠습니다."), "어, 뭐라고요? 잘 먹겠습니다.")
        self.assertEqual(outside_loops("啊," + "你好," * 8 + "比较喜欢韩国的文化。"), "啊, 比较喜欢韩国的文化。")
        self.assertEqual(outside_loops("네, 네, 알겠습니다."), "네, 네, 알겠습니다.")


class UnclearLineTest(unittest.TestCase):
    LINES = [
        line("오늘 정말 반갑습니다.", confidence=-0.1),
        line("오늘 정말 반갑습니다.", confidence=-0.3),
        line("오늘 정말 반갑습니다.", confidence=-0.6),
        line("Cái món thôi các em hiểu không?", "vi", confidence=-0.26),
        line("Oui.", "fr", confidence=-0.05),
    ]

    def outcomes(self, **settings):
        out = talk([[x] for x in self.LINES], _Translator(), min_confidence=-0.5, newcomer_confidence=-0.25, **settings)
        return ["silent" if not x.translation else "unclear" if x.unclear else "spoken" for x in said(out)]

    def test_lines_heard_poorly_are_translated_but_marked(self):
        self.assertEqual(self.outcomes(unclear_confidence=-0.2), ["spoken", "unclear", "silent", "unclear", "unclear"])

    def test_without_the_setting_nothing_is_marked(self):
        self.assertEqual(self.outcomes(), ["spoken", "spoken", "silent", "silent", "silent"])


class SungLineTest(unittest.TestCase):
    song = "너의 마음 속에 내가 있다면."

    def said(self, singing, *partials):
        spoken = dataclasses.replace(line(self.song, confidence=-0.1), singing=singing)
        return [(x.translation, x.unclear) for x in said(talk([*([p] for p in partials), [spoken]], _Translator()))]

    def test_a_sung_line_is_translated_but_marked(self):
        marks = [self.said(score)[0] for score in (None, -0.7, -0.15, -0.14, 0.4)]
        self.assertEqual([unclear for _, unclear in marks], [False, False, False, True, True])
        self.assertTrue(all(translation for translation, _ in marks))

    def test_a_reused_draft_is_marked_too(self):
        self.assertEqual([unclear for _, unclear in self.said(0.4, (self.song, ""))], [True])


class FailedDraftTest(unittest.TestCase):
    whole = "내일 아침에 회사로 가야 해요."

    def translation_after(self, first_reply, delay=0.0):
        class MT(_Translator):
            async def translate(self, text, *args, **kw):
                first = not self.calls
                self.delay = delay if first else 0.0
                self.replies = {text: first_reply if first else "I have to go to work tomorrow morning."}
                return await super().translate(text, *args, **kw)

        return [x.translation for x in said(talk([[(self.whole, "")], [line(self.whole)]], MT()))]

    def test_a_line_is_asked_again_when_its_draft_failed(self):
        self.assertEqual(self.translation_after(""), ["I have to go to work tomorrow morning."])

    def test_a_good_draft_of_the_whole_line_is_reused(self):
        self.assertEqual(self.translation_after("Off to work tomorrow."), ["Off to work tomorrow."])

    def test_a_stalled_draft_is_given_up(self):
        with patch("core.pipeline.revising_processor.DRAFT_PATIENCE_SEC", 0.01):
            self.assertEqual(self.translation_after("late", delay=0.5), ["I have to go to work tomorrow morning."])


class HeadStartTest(unittest.TestCase):
    whole = "내일 아침에 회사로 다시 가야 해요."

    def run_line(self, text, head_start, slow=0.0):
        class MT(_Translator):
            async def translate(self, asked, *args, **kw):
                self.replies = {asked: f"reply {len(self.calls) + 1}"}
                self.delay = slow if len(self.calls) == 1 else 0.0
                return await super().translate(asked, *args, **kw)

        mt = MT()
        out = talk([[(" ".join(self.whole.split()[:5]), "")], [(self.whole, "")], [line(text)]], mt, head_start=head_start)
        return [(x.original, x.translation) for x in said(out)], [asked for asked, _ in mt.calls]

    def test_a_sentence_completed_by_one_word_is_ready_when_it_is_cut(self):
        self.assertEqual(self.run_line(self.whole, True), ([(self.whole, "reply 2")], [self.whole[:-4], self.whole]))

    def test_without_it_the_line_is_asked_only_after_the_cut(self):
        self.assertEqual(self.run_line(self.whole, False), ([(self.whole, "reply 2")], [self.whole[:-4], self.whole]))

    def test_a_head_start_for_other_words_is_not_used(self):
        other = "내일 아침에 회사로 다시 갈 거예요."
        said_, asked = self.run_line(other, True, slow=0.02)
        self.assertEqual((said_, asked), ([(other, "reply 3")], [self.whole[:-4], self.whole, other]))


class SpokenEarlyTest(unittest.TestCase):
    RULES = {"min_src_words": 3, "src_step_words": 1, "draft_pending": True, "sentence_slot": True, "early_speak": True, "force_prefix": True}

    def open(self, confirmed, pending, **more):
        return Partial(f"{confirmed} {pending}".strip(), "ko", 1, confirmed=confirmed, pending=pending, **more)

    def test_a_translator_that_is_down_gets_no_drafts(self):
        mt = _Translator()
        mt.degraded = True
        talk([[("오늘 저녁에 친구들과 맛있는 고기를 먹었어요.", "")]], mt)
        self.assertEqual(mt.calls, [])

    def test_a_finished_sentence_is_spoken_when_heard_twice_and_not_again_at_its_cut(self):
        mid, rest = "그리고 마침 이모가 폴란드에서", "한국어 선생님을 하고 계셨어요."
        full = f"{mid} {rest}"
        mt = _Translator({(mid, ""): "And just then, my aunt in Poland", (full, ""): "And just then, my aunt was teaching Korean in Poland."})
        out = talk([[(mid, "")], [(mid, rest)], [self.open(mid, rest, ready_end=rest)], [line(full, at=4.0)]], mt, **self.RULES)
        *pieces, final = said(out)
        self.assertEqual(" ".join(x.translation for x in pieces), "And just then, my aunt was teaching Korean in Poland.")
        self.assertEqual((pieces[-1].commit_reason, pieces[-1].decision_audio_sec), ("early", 3.0))
        self.assertEqual((final.commit_reason, final.translation), ("dot", ""))
        self.assertEqual(mt.calls.count((full, "")), 1)

    def test_words_added_after_an_early_sentence_are_translated(self):
        early = "아, 부장님 또 아재 개그."
        spoken = "Oh, manager, another dad joke."
        mt = _Translator({(early, ""): spoken, (f"{early} 최저임금.", spoken): "Minimum wage."})
        out = talk([[(early, "")], [self.open(early[:-4], early[-3:], ready_end=early[-3:])], [line(f"{early} 최저임금.")]], mt, **self.RULES)
        self.assertEqual([x.translation for x in said(out)], [spoken, "Minimum wage."])

    def test_silence_lets_a_sentence_be_spoken_that_was_heard_once(self):
        def spoken(silence):
            mt = _Translator({"어제 카페에 다녀왔습니다.": "I went to the cafe yesterday."})
            heard = [self.open("어제 카페에", "다녀왔습니다.", ready_end_eol="다녀왔습니다.", vad_silence_sec=silence)]
            return [(x.commit_reason, x.translation) for x in said(talk([heard], mt, **self.RULES))]

        self.assertEqual(spoken(0.4), [("early", "I went to the cafe yesterday.")])
        self.assertEqual(spoken(0.1), [])

    def test_a_short_finished_sentence_is_prepared_before_its_cut(self):
        mt = _Translator()
        talk([[("", "김태호로 예약했습니다.")]], mt, **self.RULES)
        self.assertEqual(mt.calls, [("김태호로 예약했습니다.", "")])

    def test_a_sentence_finished_after_a_piece_was_spoken_continues_that_piece(self):
        mid = "그리고 마침 이모가 폴란드에서"
        full = f"{mid} 한국어 선생님을 하고 계셨어요."
        mt = _Translator({(mid, ""): "And just then, my aunt", (f"{mid} 그때", ""): "And just then, my aunt", (full, "And just then,"): "my aunt was teaching."})
        talk([[(mid, "")], [(f"{mid} 그때", "")], [(full, "")]], mt, **{**self.RULES, "draft_pending": False})
        self.assertEqual(mt.calls[-1], (full, "And just then,"))


class ClauseTest(unittest.TestCase):
    clause = "제가 어제 친구들이랑 연세대에 갔는데"
    spoken = "Yesterday I went to Yonsei with my friends,"
    RULES = {"force_prefix": True, "draft_pending": True, "clause_emit": True, "clause_min_words": 4}

    def test_a_finished_korean_clause_is_spoken_on_its_first_draft(self):
        full = f"{self.clause} 사람이 너무 많았어요."
        mt = _Translator({(self.clause, ""): self.spoken, (full, self.spoken): "and it was way too crowded."})
        out = talk([[(self.clause, "사람이")], [line(full)]], mt, **self.RULES)
        self.assertEqual([x.translation for x in said(out)], [self.spoken, "and it was way too crowded."])

    def test_a_clause_already_drafted_is_spoken_without_a_second_request(self):
        mt = _Translator({(self.clause, ""): self.spoken})
        out = talk([[("", f"{self.clause} 사람이")], [("", f"{self.clause} 사람이 너무")], [("", f"{self.clause} 사람이 너무 많았")]], mt, **{**self.RULES, "min_src_words": 4, "src_step_words": 9})
        self.assertEqual([(x.commit_reason, x.translation) for x in said(out)], [("lcp", self.spoken)])
        self.assertEqual([asked for asked, _ in mt.calls].count(self.clause), 1)

    def test_a_drafted_clause_is_held_when_it_ends_in_a_number_or_is_too_short(self):
        controller = CommitController({"force_prefix": True, "agree_k": 2})
        controller.last_draft_text = "One hundred"
        self.assertEqual(controller.emit_cached_clause("제가 어제 100", 3), [])
        controller.last_draft_text = "Hi"
        self.assertEqual(controller.emit_cached_clause(self.clause, 5), [])
        controller.last_draft_text = self.spoken
        self.assertEqual(controller.emit_cached_clause(self.clause, 5), self.spoken.split())
        self.assertEqual(controller.emit_cached_clause(self.clause, 5), [])

    def test_safe_clause_cut_excludes_korean_false_positives_and_korean_commas(self):
        self.assertEqual(find_safe_clause_cut("제가 어제 카페에 갔는데 사람이".split(), 4), 4)
        self.assertEqual(find_safe_clause_cut("그 문제에 대해서 자세히 말할게요".split(), 3), 0)
        self.assertEqual(find_safe_clause_cut("이 경로를 통해서 이동합니다".split(), 3), 0)
        self.assertEqual(find_safe_clause_cut("우리를 위해서 준비한 선물".split(), 2), 0)
        self.assertEqual(find_safe_clause_cut("날씨가 좋고 그래서 나갔어요".split(), 3), 0)
        self.assertEqual(find_safe_clause_cut("동해 바다가 정말 예뻐요".split(), 2), 0)
        self.assertEqual(find_safe_clause_cut("사과, 배, 포도, 수박을 샀어요".split(), 2), 0)
        self.assertEqual(find_safe_clause_cut("When we arrived there, everyone left".split(), 4), 4)
        self.assertEqual(find_safe_clause_cut("So, well, um, like, we left".split(), 2), 0)
        self.assertEqual(find_safe_clause_cut("현지화 검수까지 하면 보통 일주일".split(), 3), 3)
        self.assertEqual(find_safe_clause_cut("사람이 너무 많아서 그냥 나왔어요".split(), 3), 3)
        self.assertEqual(find_safe_clause_cut("시각적인 자료도 풍부한데 저작권 걱정도".split(), 3), 3)
        self.assertEqual(find_safe_clause_cut("물냉면 비빔면 중에 뭘로 하실래요".split(), 2), 0)
        self.assertEqual(find_safe_clause_cut("오늘 점심은 라면 먹고 싶어요".split(), 3), 0)
        self.assertEqual(find_safe_clause_cut("그래서 말인데 근데 내일 만나요".split(), 3), 0)
        self.assertEqual(find_safe_clause_cut("그 방의 정가운데 서 있었어요".split(), 3), 0)
        self.assertEqual(find_safe_clause_cut("동네에서 한군데 찾아 봤어요".split(), 2), 0)
        self.assertEqual(find_safe_clause_cut("오늘 오후에 보고서 제출해야 해요".split(), 3), 0)
        self.assertEqual(find_safe_clause_cut("손님 여기로 어서 오세요".split(), 3), 0)
        self.assertEqual(find_safe_clause_cut("어제 보낸 편지만 남아 있어요".split(), 3), 0)
        self.assertEqual(find_safe_clause_cut("이 문제에 관련해서 논의해 봐요".split(), 3), 0)
        self.assertTrue(has_unstable_number_tail("앞으로 열흘"))
        self.assertFalse(has_unstable_number_tail("어제 카페에 갔는데"))

    def test_same_utterance_tolerates_comma_drift_but_preserves_question_mark(self):
        self.assertTrue(same_utterance("아, 성낙지. 그건 회랑은 좀 달라요.", "아 성낙지. 그건 회랑은 좀 달라요."))
        self.assertFalse(same_utterance("괜찮아요?", "괜찮아요."))
        self.assertFalse(same_utterance("괜찮아요？", "괜찮아요。"))
        self.assertFalse(same_utterance("3.5 버전이에요.", "35 버전이에요."))
        self.assertFalse(same_utterance("2:30에 만나요.", "230에 만나요."))


if __name__ == "__main__":
    unittest.main()
