import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.components.singing import detector
from core.components.singing.detector import SR, SingingDetector, judged_span, log_mel


class JudgedSpanTest(unittest.TestCase):
    def test_a_short_line_is_judged_with_what_came_before_it(self):
        self.assertEqual(judged_span(10.0, 11.0), (8.0, 11.0))

    def test_a_long_line_is_judged_by_its_last_seconds(self):
        self.assertEqual(judged_span(10.0, 14.0), (10.0, 14.0))
        self.assertEqual(judged_span(10.0, 20.0), (15.0, 20.0))

    def test_nothing_lies_before_the_first_second(self):
        self.assertEqual(judged_span(0.5, 1.0), (0.0, 1.0))


class LogMelTest(unittest.TestCase):
    def test_a_tone_is_loudest_in_its_own_band(self):
        tone = lambda hz: np.sin(2 * np.pi * hz * np.arange(SR) / SR).astype(np.float32)
        low, high = log_mel(tone(200)), log_mel(tone(3000))
        self.assertEqual(low.shape, (64, 101))
        self.assertLess(low.mean(1).argmax(), 8)
        self.assertGreater(high.mean(1).argmax(), 35)

    def test_silence_stays_finite(self):
        self.assertTrue(np.isfinite(log_mel(np.zeros(SR, np.float32))).all())


class ScoreTest(unittest.TestCase):
    audio = np.zeros(3 * SR, np.float32)

    def judge(self, run, audio=None):
        judge = SingingDetector()
        judge.__dict__["_net"] = run and SimpleNamespace(run=run)
        return judge.score(self.audio if audio is None else audio)

    def test_singing_is_weighed_against_speech(self):
        chances = np.zeros((1, 527), np.float32)
        chances[0, [detector.SPEECH, detector.SINGING]] = 0.2, 0.7
        self.assertEqual(self.judge(lambda *_: [chances]), 0.5)

    def test_too_little_audio_has_no_score(self):
        self.assertIsNone(self.judge(self.fail, self.audio[: SR // 4]))

    def test_a_failure_costs_the_score_and_not_the_line(self):
        def broken(*_):
            raise RuntimeError("bad input")

        with self.assertLogs(detector.log, "WARNING"):
            self.assertIsNone(self.judge(broken))

    def test_without_the_model_nothing_is_scored_and_it_is_said_once(self):
        with tempfile.TemporaryDirectory() as folder, self.assertLogs(detector.log, "WARNING") as logs:
            judge = SingingDetector(Path(folder) / "missing.onnx")
            self.assertEqual([judge.score(self.audio), judge.score(self.audio)], [None, None])
        self.assertEqual(len(logs.output), 1)

    def test_an_unreadable_model_is_treated_like_a_missing_one(self):
        with tempfile.TemporaryDirectory() as folder, self.assertLogs(detector.log, "WARNING"):
            path = Path(folder) / "broken.onnx"
            path.write_bytes(b"not a model")
            self.assertIsNone(SingingDetector(path).score(self.audio))


if __name__ == "__main__":
    unittest.main()
