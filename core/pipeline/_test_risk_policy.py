import unittest

from core.pipeline.risk_policy import (
    MonotonicRiskPolicy,
    RiskSignals,
    conformal_threshold,
    signals_from_raw,
)


class RiskPolicyTests(unittest.TestCase):
    def test_monotonicity_and_reversibility_ladder(self):
        policy = MonotonicRiskPolicy()
        safe = signals_from_raw(
            min_margin=4.0, mean_logprob=-0.02, divergence=0.0,
            edge_dist_sec=1.6, agreement_count=3, overlap_prob=0.0,
            acoustic_risk=0.0, word_age_sec=1.8,
        )
        risky = signals_from_raw(
            min_margin=0.2, mean_logprob=-0.6, divergence=0.9,
            edge_dist_sec=0.1, agreement_count=1, overlap_prob=0.7,
            acoustic_risk=0.6, word_age_sec=0.1,
        )
        self.assertLess(policy.score(safe), policy.score(risky))
        self.assertEqual(policy.decide(safe), "spoken_tts")
        self.assertEqual(policy.decide(risky), "wait")
        self.assertEqual(policy.decide(safe, has_repair_contradiction=True), "spoken_repair")
        self.assertLessEqual(policy.tau_tts, policy.tau_caption)
        self.assertLessEqual(policy.tau_caption, policy.tau_draft)

    def test_each_signal_increases_risk_monotonically(self):
        policy = MonotonicRiskPolicy()
        base = RiskSignals(0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2)
        base_score = policy.score(base)
        fields = [
            "inv_margin", "inv_confidence", "divergence", "edge_prox",
            "disagreement", "overlap_prob", "acoustic_risk", "freshness",
        ]
        for f in fields:
            kw = {k: getattr(base, k) for k in fields}
            kw[f] = 0.9
            self.assertGreater(policy.score(RiskSignals(**kw)), base_score)

    def test_conformal_threshold(self):
        thr = conformal_threshold([0.1, 0.3, 0.5, 0.7, 0.9], [0, 1, 1, 1, 1], alpha=0.25)
        self.assertEqual(thr, 0.3)


if __name__ == "__main__":
    unittest.main()
