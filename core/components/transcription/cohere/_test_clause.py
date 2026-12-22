import unittest

from core.components.transcription.cohere.transcriber import CohereTranscriber, find_clause_cut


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
