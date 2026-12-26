import unittest

from core.pipeline.spoken_ledger import (
    SpeakerPausePrior,
    SpokenTextLedger,
    collapse_immediate_stutter,
    has_stutter_repeat,
)


class SpokenLedgerTests(unittest.TestCase):
    def test_speaker_adaptive_pause_prior(self):
        prior = SpeakerPausePrior()
        self.assertEqual(prior.threshold("S1"), 0.8)
        for p in (0.3, 0.35, 0.4, 0.38):
            prior.observe("S1", p)
        for p in (0.9, 1.0, 1.1, 1.2):
            prior.observe("S2", p)
        self.assertLess(prior.threshold("S1"), prior.threshold("S2"))
        self.assertGreaterEqual(prior.threshold("S1"), 0.55)
        self.assertLessEqual(prior.threshold("S2"), 1.35)

    def test_stutter_detection_and_collapse(self):
        self.assertTrue(has_stutter_repeat("Mild is, mild is good. I, I got one."))
        self.assertEqual(collapse_immediate_stutter("I, I got one"), "I got one")
        self.assertFalse(has_stutter_repeat("See you on Thursday."))

    def test_spoken_text_ledger_emits_concise_repairs(self):
        ledger = SpokenTextLedger(window_sec=10.0)
        ledger.record(2.0, "S1", "화요일에 봬요.", "See you Tuesday.")
        no_rep = ledger.check_repair(4.0, "S1", "좋은 하루 보내세요.", "Have a great day.")
        self.assertIsNone(no_rep)
        rep_day = ledger.check_repair(5.0, "S1", "아니 수요일이요.", "Sorry, Wednesday.")
        self.assertIsNotNone(rep_day)
        self.assertEqual(rep_day.kind, "day")
        self.assertEqual(rep_day.phrase, "Wednesday, rather")

        ledger.record(12.0, "S2", "11월 3일에 론칭합니다.", "We launch November 3.")
        rep_num = ledger.check_repair(14.0, "S2", "아 3일 말고 4일이요.", "Wait no, the 4th.")
        self.assertIsNotNone(rep_num)
        self.assertEqual(rep_num.kind, "number")
        self.assertEqual(rep_num.phrase, "4, rather")

        # Different speaker does not repair S2's utterance
        other_spk = ledger.check_repair(15.0, "S1", "아니 5일", "No, 5.")
        self.assertIsNone(other_spk)


if __name__ == "__main__":
    unittest.main()
