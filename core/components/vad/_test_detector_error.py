import unittest
from types import SimpleNamespace

import numpy as np

from core.components.transcription.cohere.transcriber import CohereTranscriber
from core.components.vad.silero import SileroVad
from core.pipeline.revise import RevisingCascadePipeline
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
        cascade = SimpleNamespace(parts={"vad": vad})
        self.assertEqual(RevisingCascadePipeline._vad_silence_sec(cascade), 0.0)


if __name__ == "__main__":
    unittest.main()
