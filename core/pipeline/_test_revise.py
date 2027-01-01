import asyncio
import dataclasses
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from core.components.registry import Transcribed, Translated
from core.pipeline.revise import (
    outside_loops,
    RevisingCascadePipeline,
    align_unspoken_suffix,
    find_safe_clause_cut,
    has_unstable_number_tail,
    is_looping,
    lcp_length,
    next_commit_tokens,
    same_utterance,
)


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


class _FakeTranscriber:
    def __init__(self, steps):
        self.steps = list(steps)
        self.confirmed = ""
        self.confirmed_languages = []
        self.candidates = ["ko", "en"]
        self.language = ""
        self.fed_samples = 0

    def start(self, **_):
        pass

    async def transcribe(self, audio: bytes):
        self.fed_samples += len(audio) // 2
        confirmed, langs_, emitted = self.steps.pop(0)
        self.confirmed = confirmed
        self.confirmed_languages = langs_
        return emitted

    async def flush(self, reason, speech=None):
        return []

    async def finish(self):
        if not self.confirmed:
            return []
        txt = self.confirmed
        self.confirmed = ""
        return [Transcribed(txt, "ko", "finish", self.fed_samples / 16000.0, 1.0)]


class _FakeTranslator:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []

    def start(self, **_):
        pass

    async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
        self.calls.append((text, prefix))
        if (text, prefix) in self.mapping:
            return self.mapping[(text, prefix)], source_lang or "ko"
        return self.mapping[text], source_lang or "ko"


class RevisingPipelineEndToEndTest(unittest.TestCase):
    def test_no_draft_spans_two_languages(self):
        def job(text):
            pipe = RevisingCascadePipeline.__new__(RevisingCascadePipeline)
            pipe.settings = RevisingCascadePipeline.validate({})
            pipe.own_lang, pipe.target_lang, pipe.said_so_far = "", "en", []
            pipe._reset_open()
            tr = SimpleNamespace(
                settings={"open_languages": True, "split_language_turns": True},
                confirmed=text, confirmed_languages=["en"] * len(text.split()), word_language_heard=lambda: "en",
            )
            pipe.parts = {"translation": object(), "transcription": tr}
            return pipe._prepare_revise()

        self.assertIsNone(job("Because if you're adding another QA cycle, QA 한 사이클 더 돌리면 되니까"))
        self.assertEqual(job("QA 한 사이클 더 돌리면 되니까")["src_lang"], "ko")

    def test_words_nobody_said_are_not_drafted_and_leave_nothing_behind(self):
        def pipe_with(unvoiced):
            pipe = RevisingCascadePipeline.__new__(RevisingCascadePipeline)
            pipe.settings = RevisingCascadePipeline.validate({})
            pipe.own_lang, pipe.target_lang, pipe.said_so_far = "", "ko", []
            pipe._cancel_revise()
            pipe._reset_open()
            pipe._lines_dropped = 0
            tr = SimpleNamespace(
                settings={}, confirmed="Thank you for watching this", confirmed_languages=["en"] * 5,
                lines_dropped=0, is_open_line_unvoiced=lambda: unvoiced,
            )
            pipe.parts = {"translation": object(), "transcription": tr}
            return pipe

        self.assertIsNone(pipe_with(True)._prepare_revise())
        pipe = pipe_with(False)
        self.assertIsNotNone(pipe._prepare_revise())
        self.assertFalse(pipe._dropped_lines())
        pipe.last_src, pipe.spoken_tokens = "Thank you", ["감사합니다."]
        pipe.parts["transcription"].lines_dropped = 1
        self.assertTrue(pipe._dropped_lines())
        self.assertFalse(pipe._dropped_lines())
        pipe._forget_open_line()
        self.assertEqual((pipe.last_src, pipe.spoken_tokens), ("", []))

    def test_a_loop_does_not_silence_the_sentence_after_it(self):
        pipe = RevisingCascadePipeline.__new__(RevisingCascadePipeline)
        pipe.settings = RevisingCascadePipeline.validate({"min_confidence": -0.5})
        stuck = ["Qu'est-ce que t'es confortable ?"] * 3
        self.assertTrue(pipe._is_doubtful(stuck[0], -0.1, stuck))
        self.assertFalse(pipe._is_doubtful("돼지고기를 못 먹어요.", -0.1, stuck))
        self.assertFalse(pipe._is_doubtful("네.", -0.1, ["네."] * 3))

    def test_a_doubtful_commit_stays_silent_unless_its_sentence_was_already_begun(self):
        pipe = RevisingCascadePipeline.__new__(RevisingCascadePipeline)
        pipe.settings = RevisingCascadePipeline.validate({"min_confidence": -0.3})
        pipe.parts, pipe.own_lang, pipe.target_lang = {"translation": _FakeTranslator({("아이고.", ""): "Oh dear."})}, "", "en"
        item = Transcribed("아이고.", "ko", "vad", 1.0, 0.0, -0.9)
        state = {"last_src": "", "last_draft_text": "", "last_draft_lang": "", "context": []}
        silent = asyncio.run(pipe._translate_one(item, spoken_tokens=[], **state))
        sure = asyncio.run(pipe._translate_one(dataclasses.replace(item, confidence=-0.1), spoken_tokens=[], **state))
        begun = asyncio.run(pipe._translate_one(item, spoken_tokens=["Oh"], **state))
        self.assertEqual((silent.translation, silent.original), ("", "아이고."))
        self.assertEqual(sure.translation, "Oh dear.")
        self.assertTrue(begun.translation)

    def test_a_language_nobody_announced_must_arrive_in_a_confident_line(self):
        def spoken(lines, **settings):
            pipe = RevisingCascadePipeline.__new__(RevisingCascadePipeline)
            pipe.settings = RevisingCascadePipeline.validate({"min_confidence": -0.5, **settings})
            pipe.parts, pipe.own_lang, pipe.target_lang = {"translation": _FakeTranslator({t: "said" for t, _, _ in lines})}, "", "en"
            pipe.said_so_far, pipe.met_languages = [], frozenset({"ko", "en"})
            pipe.home_languages = pipe.met_languages
            pipe._reset_open()
            items = [Transcribed(text, lang, "dot", 1.0, 0.0, score) for text, lang, score in lines]
            return [bool(x.translation) for x in asyncio.run(pipe._translated(items)) if hasattr(x, "translation")]

        lines = [
            ("Non, elles ont...", "fr", -0.27),
            ("うん。", "ja", -0.01),
            ("뭐 먹었노? 아 너 먹었지.", "ko", -0.4),
            ("ヘブライ人家族はほとんど戸外で暮らしていました。", "ja", -0.05),
            ("うん。", "ja", -0.3),
        ]
        self.assertEqual(spoken(lines, newcomer_confidence=-0.25), [False, False, True, True, True])
        self.assertEqual(spoken(lines), [True] * 5)

    def test_a_line_in_the_target_language_with_foreign_words_is_translated(self):
        def said(text, lang="en", target="en", **settings):
            pipe = RevisingCascadePipeline.__new__(RevisingCascadePipeline)
            pipe.settings = RevisingCascadePipeline.validate(settings)
            pipe.parts, pipe.own_lang, pipe.target_lang = {"translation": _FakeTranslator({text: "translated"})}, "", target
            state = {"last_src": "", "last_draft_text": "", "last_draft_lang": "", "context": [], "spoken_tokens": []}
            return asyncio.run(pipe._translate_one(Transcribed(text, lang, "dot", 1.0, 0.0), **state)).translation

        self.assertEqual(said("영어로는 인풋 is king.", translate_mixed=True), "translated")
        self.assertEqual(said("영어로는 인풋 is king."), "영어로는 인풋 is king.")
        self.assertEqual(said("Input is king.", translate_mixed=True), "Input is king.")
        self.assertEqual(said("Comprehensive Input을 알게 됐어요.", "ko", "ko", translate_mixed=True), "Comprehensive Input을 알게 됐어요.")

    def test_emits_lcp_prefix_early_then_only_suffix_on_close(self):
        s1 = "만약 우리가 출시를 다음"
        s2 = "만약 우리가 출시를 다음 주로 미루면"
        s3 = "만약 우리가 출시를 다음 주로 미루면 괜찮을까요?"
        tr = _FakeTranscriber(
            [
                (s1, ["ko"] * 4, []),
                (s2, ["ko"] * 6, []),
                ("", [], [Transcribed(s3, "ko", "dot", 3.0, 3.0)]),
            ]
        )
        mt = _FakeTranslator(
            {
                s1: "If we push the launch next",
                s2: "If we push the launch to next week",
                s3: "If we push the launch to next week, is that okay?",
            }
        )
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"agree_k": 2, "mask_k": 2, "min_src_words": 4}),
            parts={"transcription": tr, "translation": mt},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            r1 = await pipe.listen(b"\x00" * 32000)
            r2 = await pipe.listen(b"\x00" * 32000)
            r3 = await pipe.listen(b"\x00" * 32000)
            return r1, r2, r3

        r1, r2, r3 = asyncio.run(run())
        self.assertEqual(r1, [])
        self.assertEqual(len(r2), 1)
        self.assertIsInstance(r2[0], Translated)
        self.assertEqual(r2[0].commit_reason, "lcp")
        self.assertEqual(r2[0].translation, "If we push")
        self.assertEqual(r2[0].decision_audio_sec, 2.0)

        trans_r3 = [x for x in r3 if isinstance(x, Translated)]
        self.assertEqual(len(trans_r3), 1)
        self.assertEqual(trans_r3[0].translation, "the launch to next week, is that okay?")
        full = " ".join([r2[0].translation, trans_r3[0].translation])
        self.assertEqual(full, "If we push the launch to next week, is that okay?")

    def test_mixed_script_same_language_passthrough_does_not_repeat_open_turn(self):
        s1 = "인풋이 왕이다라는 멘트를 했어 영어로는 인풋"
        s2 = "인풋이 왕이다라는 멘트를 했어 영어로는 인풋 is king"
        tr = _FakeTranscriber([(s1, ["ko"] * 6, []), (s2, ["ko"] * 8, [])])
        mt = _FakeTranslator({(s1, ""): s1, (s2, ""): s2})
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate(
                {"agree_k": 2, "mask_k": 2, "min_src_words": 4, "min_emit_words": 3, "clause_snap": True, "force_prefix": True, "tail_mask": True, "max_wait_words": 4}
            ),
            parts={"transcription": tr, "translation": mt},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="ko")

        async def run():
            r1 = await pipe.listen(b"\x00" * 32000)
            r2 = await pipe.listen(b"\x00" * 32000)
            return r1, r2

        r1, r2 = asyncio.run(run())
        self.assertEqual(r1, [])
        self.assertEqual(r2, [])
        self.assertEqual(pipe.spoken_tokens, [])

    def test_async_revise_does_not_block_listen_and_preserves_order_on_commit(self):
        s1 = "그리고 마침 이모가 폴란드에서"
        s2 = "그리고 마침 이모가 폴란드에서 한국어 선생님을"
        s3 = "그리고 마침 이모가 폴란드에서 한국어 선생님을 하고 계셨어요."
        tr = _FakeTranscriber(
            [
                (s1, ["ko"] * 4, []),
                (s1, ["ko"] * 4, []),
                (s2, ["ko"] * 6, []),
                (s2, ["ko"] * 6, []),
                ("", [], [Transcribed(s3, "ko", "dot", 5.0, 5.0)]),
            ]
        )
        gate = asyncio.Event()

        class _SlowTranslator(_FakeTranslator):
            async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
                if text == s1:
                    await gate.wait()
                return await super().translate(text, target_lang, source_lang, context, prefix)

        mt = _SlowTranslator(
            {
                (s1, ""): "And just then, my aunt in Poland",
                (s2, ""): "And just then, my aunt in Poland was a Korean teacher",
                (s3, "And just then,"): "my aunt worked as a Korean teacher in Poland.",
            }
        )
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate(
                {
                    "agree_k": 2,
                    "mask_k": 2,
                    "min_src_words": 4,
                    "min_emit_words": 3,
                    "clause_snap": True,
                    "force_prefix": True,
                    "tail_mask": True,
                    "async_revise": True,
                }
            ),
            parts={"transcription": tr, "translation": mt},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            r1 = await asyncio.wait_for(pipe.listen(b"\x00" * 6400), timeout=0.5)
            self.assertEqual(r1, [])
            self.assertIsNotNone(pipe._revise_task)
            gate.set()
            await asyncio.sleep(0)
            r2 = await pipe.listen(b"\x00" * 6400)
            r3 = await pipe.listen(b"\x00" * 6400)
            await asyncio.sleep(0)
            r4 = await pipe.listen(b"\x00" * 6400)
            r5 = await pipe.listen(b"\x00" * 6400)
            return r2, r3, r4, r5

        r2, r3, r4, r5 = asyncio.run(run())
        emitted = [x for batch in (r2, r3, r4, r5) for x in batch if isinstance(x, Translated)]
        self.assertEqual([x.commit_reason for x in emitted], ["lcp", "dot"])
        self.assertEqual(emitted[0].translation, "And just then,")
        self.assertEqual(emitted[1].translation, "my aunt worked as a Korean teacher in Poland.")
        self.assertEqual(mt.calls[-1], (s3, "And just then,"))

    def test_the_translator_sees_earlier_lines_as_on_the_server(self):
        settings = {"context_with_translations": True, "context_with_speakers": True}
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate(settings), parts={}, cfg=SimpleNamespace()
        )
        pipe.start(languages=["ko", "en"], target_lang="en")
        pipe._remember(
            Transcribed("밥 먹었어요?", "ko", "dot", 1.0, 1.0, speaker="Speaker 2"), "밥 먹었어요?"
        )
        pipe.memory.record_translation("밥 먹었어요?", "Have you eaten?")
        self.assertEqual(pipe._mt_context(), ["[S2 (ko): 밥 먹었어요? => Have you eaten?]"])
        self.assertIn("ko", pipe.met_languages)

    def test_force_prefix_passes_spoken_prefix_and_continues_cleanly(self):
        s1 = "그리고 마침 이모가 폴란드에서"
        s2 = "그리고 마침 이모가 폴란드에서 한국어 선생님을"
        s3 = "그리고 마침 이모가 폴란드에서 한국어 선생님을 하고 계셨어요."
        tr = _FakeTranscriber(
            [
                (s1, ["ko"] * 4, []),
                (s2, ["ko"] * 6, []),
                ("", [], [Transcribed(s3, "ko", "dot", 3.0, 3.0)]),
            ]
        )
        mt = _FakeTranslator(
            {
                (s1, ""): "And just then, my aunt in Poland",
                (s2, ""): "And just then, my aunt in Poland was a Korean teacher",
                (s3, "And just then,"): "my aunt worked as a Korean teacher in Poland.",
            }
        )
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate(
                {"agree_k": 2, "mask_k": 2, "min_src_words": 4, "min_emit_words": 3, "clause_snap": True, "force_prefix": True}
            ),
            parts={"transcription": tr, "translation": mt},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            r1 = await pipe.listen(b"\x00" * 32000)
            r2 = await pipe.listen(b"\x00" * 32000)
            r3 = await pipe.listen(b"\x00" * 32000)
            return r1, r2, r3

        r1, r2, r3 = asyncio.run(run())
        self.assertEqual(r1, [])
        self.assertEqual(r2[0].translation, "And just then,")
        trans_r3 = [x for x in r3 if isinstance(x, Translated)]
        self.assertEqual(trans_r3[0].translation, "my aunt worked as a Korean teacher in Poland.")
        self.assertEqual(mt.calls[-1], (s3, "And just then,"))

    def test_async_commit_does_not_block_listen_and_preserves_fifo_order(self):
        class SlowCommitMT:
            def __init__(self):
                self.calls = 0

            def start(self, **_):
                pass

            async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
                self.calls += 1
                delay = 0.08 if self.calls == 1 else 0.01
                await asyncio.sleep(delay)
                return f"MT:{text}", source_lang or "ko"

        tr = _FakeTranscriber(
            [
                ("", [], [Transcribed("첫 문장입니다.", "ko", "dot", 1.0, 1.0)]),
                ("", [], [Transcribed("둘째 문장입니다.", "ko", "dot", 2.0, 2.0)]),
                ("", [], []),
            ]
        )
        mt = SlowCommitMT()
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"async_revise": True, "async_commit": True}),
            parts={"transcription": tr, "translation": mt},
            cfg=None,
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            t0 = asyncio.get_running_loop().time()
            r1 = await pipe.listen(b"\x00" * 3200)
            r2 = await pipe.listen(b"\x00" * 3200)
            elapsed = asyncio.get_running_loop().time() - t0
            r_end = await pipe.finish()
            return elapsed, r1 + r2 + r_end

        elapsed, all_ev = asyncio.run(run())
        self.assertLess(elapsed, 0.05)
        trans = [x.translation for x in all_ev if isinstance(x, Translated)]
        self.assertEqual(trans, ["MT:첫 문장입니다.", "MT:둘째 문장입니다."])


class LoopRemovalTest(unittest.TestCase):
    def test_only_the_loop_is_removed(self):
        self.assertEqual(outside_loops("It's not in. " * 5), "")
        self.assertEqual(outside_loops("어, " + "그 사장님, " * 5 + "뭐라고요? 잘 먹겠습니다."), "어, 뭐라고요? 잘 먹겠습니다.")
        self.assertEqual(outside_loops("啊," + "你好," * 8 + "比较喜欢韩国的文化。"), "啊, 比较喜欢韩国的文化。")
        self.assertEqual(outside_loops("네, 네, 알겠습니다."), "네, 네, 알겠습니다.")

    def test_speech_around_a_loop_is_still_translated(self):
        class MT:
            def start(self, **_):
                pass

            async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
                return f"MT:{text}", source_lang or "ko"

        looped = "그 사장님, " * 5
        tr = _FakeTranscriber(
            [("", [], [Transcribed(text, "ko", "dot", 1.0, 1.0, -0.1)]) for text in (looped + "지금은 정말 잘 먹겠습니다.", looped)]
        )
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"min_confidence": -0.5}), parts={"transcription": tr, "translation": MT()}, cfg=None
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            return await pipe.listen(b"\x00" * 3200) + await pipe.listen(b"\x00" * 3200) + await pipe.finish()

        spoken = [x for x in asyncio.run(run()) if isinstance(x, Translated)]
        self.assertEqual([x.translation for x in spoken], ["MT:지금은 정말 잘 먹겠습니다.", ""])
        self.assertEqual(spoken[0].original, looped + "지금은 정말 잘 먹겠습니다.")


class UnclearLineTest(unittest.TestCase):
    def outcomes(self, lines, **settings):
        class MT:
            def start(self, **_):
                pass

            async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
                return f"MT:{text}", source_lang or "ko"

        tr = _FakeTranscriber([("", [], [Transcribed(*line[:2], "dot", 1.0, 1.0, line[2])]) for line in lines])
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"min_confidence": -0.5, "newcomer_confidence": -0.25, **settings}),
            parts={"transcription": tr, "translation": MT()},
            cfg=None,
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            return [x for _ in lines for x in await pipe.listen(b"\x00" * 3200) if isinstance(x, Translated)]

        return ["silent" if not x.translation else "unclear" if x.unclear else "spoken" for x in asyncio.run(run())]

    LINES = [
        ("오늘 정말 반갑습니다.", "ko", -0.1),
        ("오늘 정말 반갑습니다.", "ko", -0.3),
        ("오늘 정말 반갑습니다.", "ko", -0.6),
        ("Cái món thôi các em hiểu không?", "vi", -0.26),
        ("Oui.", "fr", -0.05),
    ]

    def test_lines_heard_poorly_are_translated_but_marked(self):
        self.assertEqual(self.outcomes(self.LINES, unclear_confidence=-0.2), ["spoken", "unclear", "silent", "unclear", "unclear"])

    def test_without_the_setting_nothing_is_marked(self):
        self.assertEqual(self.outcomes(self.LINES), ["spoken", "spoken", "silent", "silent", "silent"])


class FailedDraftTest(unittest.TestCase):
    line = "내일 아침에 회사로 가야 해요."

    def translation_after(self, first_reply):
        replies = [first_reply, "I have to go to work tomorrow morning."]
        tr = _FakeTranscriber([(self.line, ["ko"] * 5, []), ("", [], [Transcribed(self.line, "ko", "dot", 5.0, 5.0)])])

        class MT(_FakeTranslator):
            async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
                delay, reply = replies.pop(0) if isinstance(replies[0], tuple) else (0, replies.pop(0))
                await asyncio.sleep(delay)
                return reply, source_lang or ""

        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"min_src_words": 4}),
            parts={"transcription": tr, "translation": MT({})},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            await pipe.listen(b"\x00" * 6400)
            return await pipe.listen(b"\x00" * 6400)

        return [x.translation for x in asyncio.run(run()) if isinstance(x, Translated) and x.original]

    def test_a_line_is_asked_again_when_its_draft_failed(self):
        self.assertEqual(self.translation_after(""), ["I have to go to work tomorrow morning."])

    def test_a_good_draft_of_the_whole_line_is_reused(self):
        self.assertEqual(self.translation_after("Off to work tomorrow."), ["Off to work tomorrow."])

    def test_a_stalled_draft_is_given_up(self):
        with patch("core.pipeline.revise.DRAFT_PATIENCE_SEC", 0.01):
            self.assertEqual(self.translation_after((0.5, "late")), ["I have to go to work tomorrow morning."])


class HeadStartTest(unittest.TestCase):
    whole = "내일 아침에 회사로 다시 가야 해요."

    def run_line(self, line, head_start, slow=0.0):
        words = self.whole.split()
        steps = [(" ".join(words[:5]), ["ko"] * 5, []), (self.whole, ["ko"] * 6, []), ("", [], [Transcribed(line, "ko", "dot", 1.0, 1.0)])]
        calls, cancelled = [], []

        class MT(_FakeTranslator):
            async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
                calls.append((text, prefix))
                try:
                    await asyncio.sleep(slow if len(calls) == 2 else 0)
                except asyncio.CancelledError:
                    cancelled.append(text)
                    raise
                return f"reply {len(calls)}", "ko"

        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"min_src_words": 4, "async_revise": True, "async_commit": True, "head_start": head_start}),
            parts={"transcription": _FakeTranscriber(steps), "translation": MT({})},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            out = []
            for _ in steps:
                out += await pipe.listen(b"\x00" * 6400)
                await asyncio.sleep(0.01)
            return out + await pipe._harvest_commits(wait=True)

        out = [x for x in asyncio.run(run()) if isinstance(x, Translated)]
        return [(x.original, x.translation) for x in out], [text for text, _ in calls], cancelled

    def test_a_sentence_completed_by_one_word_is_ready_when_it_is_cut(self):
        out, calls, _ = self.run_line(self.whole, True)
        self.assertEqual((out, len(calls)), ([(self.whole, "reply 2")], 2))
        self.assertEqual(calls[-1], self.whole)

    def test_without_it_the_line_is_asked_only_after_the_cut(self):
        out, calls, _ = self.run_line(self.whole, False)
        self.assertEqual((out, len(calls)), ([(self.whole, "reply 2")], 2))

    def test_a_head_start_for_other_words_is_dropped_at_once(self):
        other = "내일 아침에 회사로 다시 갈 거예요."
        out, calls, cancelled = self.run_line(other, True, slow=5.0)
        self.assertEqual((out, calls[-1], cancelled), ([(other, "reply 3")], other, [self.whole]))

    def test_it_never_counts_as_a_draft(self):
        pipe = RevisingCascadePipeline(RevisingCascadePipeline.validate({}), parts={}, cfg=SimpleNamespace())
        pipe._reset_open()
        pipe.last_src, pipe.last_src_words, pipe.drafts = "a b c d", 4, [["x", "y"]]
        job = {"open_src": "a b c d e.", "n_words": 5, "ahead": True, "src_lang": "ko", "target": "en"}
        self.assertIsNone(pipe._apply_revise((job, "x y z", "ko", 1.0)))
        self.assertEqual((pipe.drafts, pipe.last_src_words, pipe.last_draft_text), ([["x", "y"]], 4, "x y z"))


class FastHarvestTest(unittest.TestCase):
    whole = "오늘 저녁에 친구들과 맛있는 고기를 먹었어요."

    def _run_cached_commit(self, fast_harvest: bool):
        steps = [
            (self.whole, ["ko"] * 6, []),
            ("", [], [Transcribed(self.whole, "ko", "dot", 1.0, 1.0)]),
        ]

        class InstantMT(_FakeTranslator):
            async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
                return "We ate delicious meat with friends tonight.", "ko"

        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({
                "min_src_words": 4,
                "async_revise": True,
                "async_commit": True,
                "head_start": True,
                "fast_harvest": fast_harvest,
            }),
            parts={"transcription": _FakeTranscriber(steps), "translation": InstantMT({})},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            await pipe.listen(b"\x00" * 6400)
            await asyncio.sleep(0.01)
            r_commit = await pipe.listen(b"\x00" * 6400)
            r_rest = await pipe.finish()
            return r_commit, r_rest

        return asyncio.run(run())

    def test_off_by_default_defers_cached_commit_to_next_listen(self):
        r_commit, r_rest = self._run_cached_commit(False)
        self.assertEqual([x for x in r_commit if isinstance(x, Translated)], [])
        self.assertEqual(len([x for x in r_rest if isinstance(x, Translated)]), 1)

    def test_fast_harvest_emits_cached_commit_in_same_listen_call(self):
        r_commit, r_rest = self._run_cached_commit(True)
        emitted = [x for x in r_commit if isinstance(x, Translated)]
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].translation, "We ate delicious meat with friends tonight.")
        self.assertEqual([x for x in r_rest if isinstance(x, Translated)], [])

    def test_fast_harvest_preserves_fifo_order_behind_slow_commit(self):
        class SlowFirstMT:
            def __init__(self):
                self.calls = 0

            def start(self, **_):
                pass

            async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
                self.calls += 1
                if self.calls == 1:
                    await asyncio.sleep(0.06)
                return f"MT:{text}", "ko"

        tr = _FakeTranscriber([
            ("", [], [Transcribed("첫 문장입니다.", "ko", "dot", 1.0, 1.0)]),
            ("", [], [Transcribed("둘째 문장입니다.", "ko", "dot", 2.0, 2.0)]),
        ])
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"async_revise": True, "async_commit": True, "fast_harvest": True}),
            parts={"transcription": tr, "translation": SlowFirstMT()},
            cfg=None,
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            t0 = asyncio.get_running_loop().time()
            r1 = await pipe.listen(b"\x00" * 3200)
            r2 = await pipe.listen(b"\x00" * 3200)
            elapsed = asyncio.get_running_loop().time() - t0
            r_end = await pipe.finish()
            return elapsed, r1, r2, r_end

        elapsed, r1, r2, r_end = asyncio.run(run())
        self.assertLess(elapsed, 0.04)
        self.assertEqual([x for x in r1 if isinstance(x, Translated)], [])
        self.assertEqual([x for x in r2 if isinstance(x, Translated)], [])
        self.assertEqual(
            [x.translation for x in r_end if isinstance(x, Translated)],
            ["MT:첫 문장입니다.", "MT:둘째 문장입니다."],
        )

    def test_degraded_translator_skips_speculative_drafts(self):
        class DegradedMT(_FakeTranslator):
            degraded = True

        tr = _FakeTranscriber([(self.whole, ["ko"] * 6, [])])
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"min_src_words": 4, "async_revise": True, "async_commit": True}),
            parts={"transcription": tr, "translation": DegradedMT({})},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")
        tr.confirmed = self.whole
        tr.confirmed_languages = ["ko"] * 6
        self.assertIsNone(pipe._prepare_revise())

    def test_sentence_slot_and_early_speak_emit_on_second_hearing_and_skip_duplicate_commit(self):
        s_mid = "그리고 마침 이모가 폴란드에서"
        s_full = "그리고 마침 이모가 폴란드에서 한국어 선생님을 하고 계셨어요."

        class _EarlyTranscriber(_FakeTranscriber):
            def __init__(self):
                super().__init__([
                    (s_mid, ["ko"] * 4, []),
                    (s_mid, ["ko"] * 4, []),
                    (s_mid, ["ko"] * 4, []),
                    ("", [], [Transcribed(s_full, "ko", "dot", 4.0, 4.0)]),
                ])
                self.settings = {"min_commit_words": 4}
                self.ready_end = ""
                self._call = 0

            async def transcribe(self, audio: bytes):
                idx = self._call
                self._call += 1
                out = await super().transcribe(audio)
                if idx == 1:
                    self.pending = "한국어 선생님을 하고 계셨어요."
                    self.ready_end = ""
                elif idx == 2:
                    self.pending = "한국어 선생님을 하고 계셨어요."
                    self.ready_end = "한국어 선생님을 하고 계셨어요."
                else:
                    self.pending = ""
                    self.ready_end = ""
                return out

        gate = asyncio.Event()

        class _ParallelMT(_FakeTranslator):
            async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
                if text == s_mid:
                    await gate.wait()
                return await super().translate(text, target_lang, source_lang, context, prefix)

        tr = _EarlyTranscriber()
        mt = _ParallelMT({
            (s_mid, ""): "And just then, my aunt in Poland",
            (s_full, ""): "And just then, my aunt was teaching Korean in Poland.",
        })
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({
                "agree_k": 2,
                "mask_k": 2,
                "min_src_words": 4,
                "async_revise": True,
                "async_commit": True,
                "fast_harvest": True,
                "draft_pending": True,
                "sentence_slot": True,
                "early_speak": True,
                "force_prefix": True,
            }),
            parts={"transcription": tr, "translation": mt},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            r1 = await pipe.listen(b"\x00" * 32000)
            r2 = await pipe.listen(b"\x00" * 32000)
            await asyncio.sleep(0)
            r3 = await pipe.listen(b"\x00" * 32000)
            gate.set()
            await asyncio.sleep(0)
            r4 = await pipe.listen(b"\x00" * 32000)
            r5 = await pipe.finish()
            return r1, r2, r3, r4, r5

        r1, r2, r3, r4, r5 = asyncio.run(run())
        self.assertEqual([x for x in r1 + r2 if isinstance(x, Translated)], [])
        early_items = [x for x in r3 if isinstance(x, Translated)]
        self.assertEqual(len(early_items), 1)
        self.assertEqual(early_items[0].commit_reason, "early")
        self.assertEqual(early_items[0].translation, "And just then, my aunt was teaching Korean in Poland.")
        self.assertEqual(early_items[0].decision_audio_sec, 3.0)
        commit_items = [x for x in r4 + r5 if isinstance(x, Translated)]
        self.assertEqual(len(commit_items), 1)
        self.assertEqual(commit_items[0].commit_reason, "dot")
        self.assertEqual(commit_items[0].translation, "")
        self.assertEqual(mt.calls.count((s_full, "")), 1)

    def test_sentence_slot_discards_stale_prefix_after_lcp_emit(self):
        s_mid = "그리고 마침 이모가 폴란드에서"
        s_full = "그리고 마침 이모가 폴란드에서 한국어 선생님을 하고 계셨어요."
        tr = _FakeTranscriber([(s_mid, ["ko"] * 4, [])])
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({
                "async_revise": True,
                "async_commit": True,
                "sentence_slot": True,
                "force_prefix": True,
            }),
            parts={"transcription": tr, "translation": _FakeTranslator({})},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")
        pipe.spoken_tokens = ["And", "just", "then,"]
        stale_job = {"open_src": s_full, "src_lang": "ko", "target": "en", "spoken_len": 0}
        state = {"last_src": "", "last_draft_text": "", "last_draft_lang": "", "spoken_tokens": pipe.spoken_tokens}
        self.assertIsNone(pipe._apply_sentence_to(state, (stale_job, "And just then, my aunt.", "ko", 1.0)))
        self.assertEqual(state["last_draft_text"], "")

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

    def test_early_speak_strict_append_translates_added_word_instead_of_dropping(self):
        tr = _FakeTranscriber([
            ("", [], [Transcribed("아, 부장님 또 아재 개그. 최저임금.", "ko", "dot", 3.0, 3.0)]),
        ])
        mt = _FakeTranslator({
            ("아, 부장님 또 아재 개그. 최저임금.", "Oh, manager, another dad joke."): "Minimum wage.",
        })
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"force_prefix": True, "early_speak": True}),
            parts={"transcription": tr, "translation": mt},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")
        pipe._early_emitted_src = "아, 부장님 또 아재 개그."
        pipe.spoken_tokens = "Oh, manager, another dad joke.".split()
        out = asyncio.run(pipe._translated([Transcribed("아, 부장님 또 아재 개그. 최저임금.", "ko", "dot", 3.0, 3.0)]))
        emitted = [x for x in out if isinstance(x, Translated)]
        self.assertEqual(emitted[0].translation, "Minimum wage.")

    def test_clause_emit_speaks_complete_korean_clause_on_first_draft_and_continues(self):
        c1 = "제가 어제 친구들이랑 연세대에 갔는데"
        full = f"{c1} 사람이 너무 많았어요."
        tr = _FakeTranscriber([
            (c1, ["ko"] * 5, []),
            (c1, ["ko"] * 5, []),
            ("", [], [Transcribed(full, "ko", "dot", 4.0, 4.0)]),
        ])
        tr.pending = "사람이"
        mt = _FakeTranslator({
            (c1, ""): "Yesterday I went to Yonsei with my friends,",
            (full, "Yesterday I went to Yonsei with my friends,"): "and it was way too crowded.",
        })
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({
                "agree_k": 2,
                "mask_k": 2,
                "min_src_words": 4,
                "force_prefix": True,
                "draft_pending": True,
                "clause_emit": True,
                "clause_min_words": 4,
            }),
            parts={"transcription": tr, "translation": mt},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            r1 = await pipe.listen(b"\x00" * 32000)
            tr.pending = ""
            r2 = await pipe.listen(b"\x00" * 32000)
            r3 = await pipe.listen(b"\x00" * 32000)
            return r1, r2, r3

        r1, r2, r3 = asyncio.run(run())
        self.assertEqual([x.translation for x in r1 if isinstance(x, Translated)], ["Yesterday I went to Yonsei with my friends,"])
        self.assertEqual([x.translation for x in r3 if isinstance(x, Translated)], ["and it was way too crowded."])

    def test_vad_neural_silence_triggers_early_speak_eol(self):
        s_full = "어제 카페에 다녀왔습니다."
        vad = SimpleNamespace(consumed=16000 * 3, voiced_until=2.6, start=lambda **_: None)
        tr = _FakeTranscriber([("", [], [])])
        tr.settings = {"min_commit_words": 3}
        tr.confirmed = "어제 카페에"
        tr.confirmed_languages = ["ko", "ko"]
        tr.ready_end = ""
        tr.ready_end_eol = "다녀왔습니다."
        tr.fed_samples = 16000 * 3
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"early_speak": True, "force_prefix": True}),
            parts={"transcription": tr, "translation": _FakeTranslator({}), "vad": vad},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")
        pipe._sent_ready = (s_full, "I went to the cafe yesterday.", "ko", "en", 3.0)
        emitted = pipe._maybe_early_speak()
        self.assertIsNotNone(emitted)
        self.assertEqual(emitted.commit_reason, "early")
        self.assertEqual(emitted.translation, "I went to the cafe yesterday.")

    def test_same_utterance_tolerates_comma_drift_but_preserves_question_mark(self):
        self.assertTrue(same_utterance("아, 성낙지. 그건 회랑은 좀 달라요.", "아 성낙지. 그건 회랑은 좀 달라요."))
        self.assertFalse(same_utterance("괜찮아요?", "괜찮아요."))
        self.assertFalse(same_utterance("괜찮아요？", "괜찮아요。"))
        self.assertFalse(same_utterance("3.5 버전이에요.", "35 버전이에요."))
        self.assertFalse(same_utterance("2:30에 만나요.", "230에 만나요."))

    def test_sentence_slot_respects_min_commit_words_to_avoid_starving_lcp(self):
        tr = _FakeTranscriber([("", [], [])])
        tr.settings = {"min_commit_words": 4}
        tr.confirmed = "Wait,"
        tr.pending = "이모?"
        tr.confirmed_languages = ["en"]
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({
                "min_src_words": 3,
                "src_step_words": 1,
                "draft_pending": True,
                "sentence_slot": True,
                "force_prefix": True,
            }),
            parts={"transcription": tr, "translation": _FakeTranslator({})},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")
        self.assertIsNone(pipe._prepare_sentence())

    def test_sentence_slot_prefetches_short_finished_sentence_below_min_src_words(self):
        tr = _FakeTranscriber([("", [], [])])
        tr.settings = {"min_commit_words": 2}
        tr.confirmed = ""
        tr.pending = "김태호로 예약했습니다."
        tr.confirmed_languages = []
        tr.heard_language = "ko"
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({
                "min_src_words": 3,
                "src_step_words": 1,
                "draft_pending": True,
                "sentence_slot": True,
                "force_prefix": True,
            }),
            parts={"transcription": tr, "translation": _FakeTranslator({})},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")
        self.assertIsNone(pipe._prepare_revise())
        job = pipe._prepare_sentence()
        self.assertIsNotNone(job)
        self.assertEqual(job["open_src"], "김태호로 예약했습니다.")

    def test_context_with_translations_opt_in_and_preserves_source_loop_check(self):
        default_cfg = RevisingCascadePipeline.validate({})
        self.assertFalse(default_cfg["context_with_translations"])

        seen_contexts = []

        class _RecordingTranslator:
            def start(self, **_):
                pass

            async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
                seen_contexts.append(list(context or ()))
                return {"첫 번째 문장입니다.": "This is the first sentence.", "두 번째 문장입니다.": "This is the second sentence."}.get(text, text), source_lang or "ko"

        t1 = Transcribed("첫 번째 문장입니다.", "ko", "dot", 1.0, 1.0)
        t2 = Transcribed("두 번째 문장입니다.", "ko", "dot", 2.0, 2.0)
        tr = _FakeTranscriber([("", [], [t1]), ("", [], [t2])])
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"context_with_translations": True, "min_confidence": -0.5}),
            parts={"transcription": tr, "translation": _RecordingTranslator()},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")

        async def run():
            await pipe.listen(b"\x00" * 32000)
            await pipe.listen(b"\x00" * 32000)

        asyncio.run(run())
        self.assertEqual(seen_contexts[0], [])
        self.assertEqual(seen_contexts[1], ["첫 번째 문장입니다. => This is the first sentence."])
        self.assertEqual(pipe.said_so_far, ["첫 번째 문장입니다.", "두 번째 문장입니다."])

    def test_cached_clause_emit_fires_without_second_mt_call(self):
        c1 = "제가 어제 친구들이랑 연세대에 갔는데"
        tr = _FakeTranscriber([("", [], [])])
        tr.confirmed = ""
        tr.pending = f"{c1} 사람이"
        tr.confirmed_languages = []
        tr.heard_language = "ko"
        tr.decode_step = 2
        pipe = RevisingCascadePipeline(
            RevisingCascadePipeline.validate({"clause_emit": True, "clause_min_words": 4, "force_prefix": True}),
            parts={"transcription": tr, "translation": _FakeTranslator({})},
            cfg=SimpleNamespace(),
        )
        pipe.start(languages=["ko", "en"], target_lang="en")
        pipe._seen_clause_src = c1
        pipe._seen_clause_step = 1
        pipe.last_src = c1
        pipe.last_draft_text = "Yesterday I went to Yonsei University with my friends,"
        pipe.last_draft_lang = "ko"
        pipe._sent_ready = (c1, "stale", "ko", "en", 0.0, 0.0)
        pipe._sent_src = c1
        ev = pipe._maybe_cached_clause_emit()
        self.assertIsNotNone(ev)
        self.assertEqual(ev.commit_reason, "lcp")
        self.assertEqual(ev.translation, "Yesterday I went to Yonsei University with my friends,")
        self.assertEqual(pipe._clause_emitted_words, 5)
        self.assertIsNone(pipe._sent_ready)
        self.assertEqual(pipe._sent_src, "")
        self.assertIsNone(pipe._maybe_cached_clause_emit())

        from core.pipeline.commit_controller import CommitController

        ctrl = CommitController({"force_prefix": True, "agree_k": 2})
        ctrl.last_draft_text = "One hundred"
        self.assertEqual(ctrl.emit_cached_clause("제가 어제 100", 3), [])
        self.assertEqual(ctrl.drafts, [])
        ctrl.last_draft_text = "Hi"
        self.assertEqual(ctrl.emit_cached_clause("제가 어제 친구들이랑 연세대에 갔는데", 5), [])
        self.assertEqual(ctrl.drafts, [])


if __name__ == "__main__":
    unittest.main()
