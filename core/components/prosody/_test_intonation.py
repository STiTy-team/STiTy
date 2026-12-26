import unittest

import numpy as np

from core.components.prosody.intonation import (
    detect_rising_intonation,
    is_ambiguous_korean_ending,
)


def _sweep(f_start: float, f_end: float, dur_sec: float = 0.4, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sr * dur_sec), dtype=np.float32) / sr
    freqs = np.linspace(f_start, f_end, t.size, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freqs) / sr
    sig = np.sin(phase) + 0.4 * np.sin(2.0 * phase) + 0.2 * np.sin(3.0 * phase)
    return (0.2 * sig / np.max(np.abs(sig))).astype(np.float32)


class IntonationTests(unittest.TestCase):
    def test_detects_rising_vs_falling_pitch(self):
        rise = _sweep(150.0, 220.0, 0.4)
        fall = _sweep(200.0, 140.0, 0.4)
        r_res = detect_rising_intonation(rise, text="괜찮아요.", lang="ko", snr_db=20.0)
        f_res = detect_rising_intonation(fall, text="괜찮아요.", lang="ko", snr_db=20.0)
        self.assertTrue(r_res.rising)
        self.assertEqual(r_res.tag_hint, "[rising_intonation]")
        self.assertFalse(f_res.rising)
        self.assertLess(f_res.slope_st_per_sec, 0.0)
        self.assertLess(f_res.latency_ms, 5.0)

    def test_gates_explicit_question_and_low_snr(self):
        rise = _sweep(150.0, 220.0, 0.4)
        self.assertFalse(is_ambiguous_korean_ending("괜찮아요?"))
        self.assertTrue(is_ambiguous_korean_ending("괜찮아요."))
        self.assertFalse(detect_rising_intonation(rise, text="괜찮아요?", lang="ko", snr_db=20.0).rising)
        self.assertFalse(detect_rising_intonation(rise, text="괜찮아요.", lang="ko", snr_db=5.0).rising)
        self.assertFalse(detect_rising_intonation(rise, text="Okay.", lang="en", snr_db=20.0).rising)


if __name__ == "__main__":
    unittest.main()
