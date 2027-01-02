import unittest

import numpy as np

from core.components.transcription.cohere.transcriber import CohereTranscriber
from core.components.vad.silero import SileroVad
from core.utils.audio import to_pcm_bytes


def broken(*_, **__):
    raise RuntimeError("detector failed")


def failed_detector() -> SileroVad:
    vad = SileroVad.__new__(SileroVad)
    vad.settings = {}
    vad.iterator = broken
    vad.buffer = np.empty(0, dtype=np.float32)
    vad.disabled = False
    vad.consumed = 32000
    vad.voiced_until = 1.0
    vad.spans = []
    vad.heard = None
    assert vad.detect(to_pcm_bytes(np.zeros(1600, dtype=np.float32))) is None
    return vad


class AfterTheDetectorFails(unittest.TestCase):
    def test_it_stays_off_without_raising(self):
        vad = failed_detector()
        self.assertTrue(vad.disabled)
        self.assertIsNone(vad.detect(b"\0\0" * 1600))

    def test_silence_is_unknown_and_not_an_error(self):
        vad = failed_detector()
        transcriber = CohereTranscriber.__new__(CohereTranscriber)
        transcriber._vad = vad
        self.assertEqual(transcriber._vad_silence_sec(), 0.0)

    def test_adaptive_silence_shortens_only_after_long_turn_threshold(self):
        from core.components.vad.silero import adaptive_silence_ms

        self.assertEqual(adaptive_silence_ms(800, 0.0), 800)
        self.assertEqual(adaptive_silence_ms(800, 10.0), 800)
        self.assertEqual(adaptive_silence_ms(800, 15.0), 650)
        self.assertEqual(adaptive_silence_ms(800, 20.0), 500)
        self.assertEqual(adaptive_silence_ms(800, 30.0), 500)
        self.assertEqual(adaptive_silence_ms(400, 15.0), 400)
        vad = SileroVad.__new__(SileroVad)
        vad.turn_started = 0.0
        vad.note_commit(12.5)
        self.assertEqual(vad.turn_started, 12.5)
        vad.note_commit(5.0)
        self.assertEqual(vad.turn_started, 12.5)


if __name__ == "__main__":
    unittest.main()
