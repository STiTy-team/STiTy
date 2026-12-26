import unittest

import numpy as np

from core.components.overlap.powerset import (
    DEFAULT_OVERLAP_MODEL,
    PowersetOverlapDetector,
    should_protect_backchannel,
)


class PowersetOverlapTests(unittest.TestCase):
    def test_backchannel_protection(self):
        self.assertTrue(should_protect_backchannel("네.", True))
        self.assertTrue(should_protect_backchannel("no", True))
        self.assertFalse(should_protect_backchannel("네.", False))
        self.assertFalse(should_protect_backchannel("안녕하세요 오늘", True))

    def test_silence_and_latency_real_model(self):
        if not DEFAULT_OVERLAP_MODEL.is_file():
            self.skipTest("overlap model not installed")
        det = PowersetOverlapDetector(num_threads=2)
        sil = np.zeros(32000, dtype=np.float32)
        res = det.detect(sil)
        self.assertFalse(res.overlap)
        self.assertFalse(res.freeze_speaker_prior)
        self.assertLess(res.overlap_prob, 0.2)
        self.assertLess(res.latency_ms, 50.0)


if __name__ == "__main__":
    unittest.main()
