import unittest

from core.components.transcription.cohere.transcriber import CohereTranscriber, find_clause_cut, find_unmarked_end


class ClauseCommitTest(unittest.TestCase):
    def test_disabled_by_default(self):
        cfg = CohereTranscriber.validate({}, kind="transcription")
        self.assertEqual(cfg["clause_commit_min_words"], 0)
        self.assertEqual(find_clause_cut(["a", "b,", "c", "d", "e", "f"], 0), 0)

    def test_korean_connective_ending_triggers_clause_cut(self):
        words = ["제가", "어제", "친구들이랑", "연세대에", "갔는데", "사람이", "많았어요"]
        self.assertEqual(find_clause_cut(words, 5), 5)

    def test_english_comma_and_subordinator_trigger_clause_cut(self):
        w1 = ["So", "when", "we", "went", "there,", "everyone", "was", "ready"]
        self.assertEqual(find_clause_cut(w1, 5), 5)
        w2 = ["We", "decided", "to", "wait", "here", "because", "traffic", "was", "bad"]
        self.assertEqual(find_clause_cut(w2, 5), 5)

    def test_filler_comma_is_skipped(self):
        words = ["So,", "I", "think,", "um,", "well,", "we", "should", "wait"]
        self.assertEqual(find_clause_cut(words, 5), 0)

    def test_cut_at_language_turns_splits_mid_buffer_interruption_and_is_off_by_default(self):
        default_cfg = CohereTranscriber.validate({}, kind="transcription")
        self.assertFalse(default_cfg["cut_at_language_turns"])

        tr_off = CohereTranscriber(
            CohereTranscriber.validate({"split_language_turns": True, "min_commit_words": 2}, kind="transcription"),
            cfg=None,
        )
        words = "Because if you're adding another QA cycle, QA 한 사이클 더 돌리면 되니까".split()
        tr_off.confirmed_languages = ["en"] * 7 + ["ko"] * 6
        self.assertEqual(tr_off._find_cut(words), (0, "seg"))

        tr_on = CohereTranscriber(
            CohereTranscriber.validate(
                {"split_language_turns": True, "cut_at_language_turns": True, "min_commit_words": 2},
                kind="transcription",
            ),
            cfg=None,
        )
        tr_on.confirmed_languages = ["en"] * 7 + ["ko"] * 6
        self.assertEqual(tr_on._find_cut(words), (7, "seg"))

        inline_words = "QA 한 사이클 더 돌리면 되니까".split()
        tr_on.confirmed_languages = ["ko"] * len(inline_words)
        self.assertEqual(tr_on._find_cut(inline_words), (0, "seg"))

        short_dot = ["네.", "Hello", "world"]
        tr_on.confirmed_languages = ["ko", "en", "en"]
        self.assertEqual(tr_on._find_cut(short_dot), (0, "seg"))

        tr_on.heard_language = "ko"
        tr_on.confirmed_languages = ["en"]
        self.assertEqual(tr_on._find_cut(words), (7, "seg"))


def test_a_sentence_without_its_period_is_cut_before_the_next_one():
    assert find_unmarked_end("한국어를 좀 배우면 재밌겠다 그러니까 한국 사람".split(), 4) == 4
    assert find_unmarked_end("이렇게 얘기를 했어 그래서 외국어를".split(), 4) == 0
    assert find_unmarked_end("한국어를 좀 배우면 좋은데 그래서 한국 사람".split(), 4) == 0
    assert find_unmarked_end("한국어를 좀 배우면 재밌겠다 이렇게 생각했어".split(), 4) == 0
