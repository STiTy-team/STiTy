from types import SimpleNamespace
import unittest

import numpy as np

from core.components.overlap.separator import SeparationResult
from core.components.transcription.cohere.worker import SR, LocalAgreementStream


class _FakeModel:
    latin_language = "en"
    prompt = staticmethod(lambda lang: [1])
    starts_word = staticmethod(lambda i: True)

    def __init__(self):
        self.word_scores = []
        self.speaker = "S1"
        self.calls = 0

    def hypothesis_in(self, audio, languages, forced, want_align, tail, beams, **kw):
        self.calls += 1
        marker = float(audio[0]) if audio.size else 0.0
        if marker > 0.75:
            words = [(w, [i + 10]) for i, w in enumerate(["Wow,", "this", "place", "is", "packed."])]
            self.word_scores = [(-0.08, 1)] * len(words)
            self.speaker = "S2"
            return words, None, "en"
        if marker < -0.75:
            words = [(w, [i + 20]) for i, w in enumerate(["여기가", "을지로에서", "제일", "유명한", "집이에요."])]
            self.word_scores = [(-0.06, 1)] * len(words)
            self.speaker = "S1"
            return words, None, "ko"
        words = [(w, [i + 30]) for i, w in enumerate(["여기가", "을지로에서", "제일", "유명한", "집이에요."])]
        self.word_scores = [(-0.07, 1)] * len(words)
        self.speaker = "S1"
        return words, None, "ko"


class _FakeDetector:
    def __init__(self, probs):
        self._probs = list(probs)
        self._idx = 0

    def detect(self, audio):
        p = self._probs[min(self._idx, len(self._probs) - 1)]
        self._idx += 1
        return SimpleNamespace(overlap_prob=p, overlap=p >= 0.25)


class _FakeSeparator:
    def __init__(self):
        self.calls = 0

    def separate(self, audio, sample_rate=SR):
        self.calls += 1
        t1 = np.full_like(audio, -0.9)
        t2 = np.full_like(audio, 0.9)
        return SeparationResult([t1, t2], 12.0)


class OverlapRecoveryStreamTests(unittest.TestCase):
    def test_clean_stream_never_invokes_separator(self):
        model = _FakeModel()
        det = _FakeDetector([0.05] * 20)
        sep = _FakeSeparator()
        stream = LocalAgreementStream(
            model,
            None,
            hop=0.5,
            poll=0.5,
            window=20.0,
            keep=6.0,
            agreement=2,
            endpoint_silence=0.0,
            languages=["ko", "en"],
            overlap_detection=True,
            overlap_detector=det,
            overlap_recovery=True,
            overlap_separator=sep,
        )
        stream.feed(np.full(SR * 3, 0.1, dtype=np.float32))
        stream.close()
        self.assertEqual(sep.calls, 0)
        self.assertEqual(stream.pop_secondary(), [])

    def test_bilingual_overlap_emits_secondary_and_preserves_primary(self):
        model = _FakeModel()
        det = _FakeDetector([0.1, 0.85, 0.90, 0.80, 0.10, 0.05])
        sep = _FakeSeparator()
        stream = LocalAgreementStream(
            model,
            None,
            hop=0.5,
            poll=0.5,
            window=20.0,
            keep=6.0,
            agreement=2,
            endpoint_silence=0.0,
            languages=["ko", "en"],
            overlap_detection=True,
            overlap_detector=det,
            overlap_recovery=True,
            overlap_separator=sep,
        )
        stream.feed(np.full(SR * 3, 0.1, dtype=np.float32))
        stream.close()
        sec = stream.pop_secondary()
        self.assertEqual(sep.calls, 1)
        self.assertEqual(len(sec), 1)
        self.assertEqual(sec[0]["language"], "en")
        self.assertEqual(sec[0]["speaker"], "S2")
        self.assertIn("packed", sec[0]["text"])
        self.assertEqual(stream.lang, "ko")


if __name__ == "__main__":
    unittest.main()
