import unittest

from core.pipeline.divergence import (
    classify_divergence,
    format_dual_beam_source,
    semantic_score_divergence,
)


class DivergenceTests(unittest.TestCase):
    def test_low_risk_commits_fast(self):
        self.assertEqual(classify_divergence(["Hello,"], ["hello."]).action, "commit_fast")
        self.assertEqual(classify_divergence(["um", "okay"], ["okay"]).action, "commit_fast")

    def test_high_risk_holds_and_medium_sends_dual_beam(self):
        neg = classify_divergence(["I", "will", "go"], ["I", "will", "not", "go"], beam_diff=0.1)
        self.assertEqual(neg.kind, "negation")
        self.assertEqual(neg.action, "hold")
        ent = classify_divergence(["Call", "Kim", "now"], ["Call", "Lim", "now"], beam_diff=0.4)
        self.assertEqual(ent.kind, "entity")
        self.assertEqual(ent.action, "dual_beam_mt")

    def test_semantic_score_and_dual_prompt(self):
        self.assertEqual(semantic_score_divergence([-0.2, -0.2], [-0.2, -0.2]), 0.0)
        self.assertGreater(semantic_score_divergence([-0.1, -0.1], [-2.5, -2.5]), 0.8)
        self.assertIn("Alt ASR reading", format_dual_beam_source("go home", "no home"))
        self.assertEqual(format_dual_beam_source("same", "same"), "same")


if __name__ == "__main__":
    unittest.main()
