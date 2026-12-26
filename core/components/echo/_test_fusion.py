import unittest

import numpy as np

from core.components.echo.fusion import ThreeClueEchoFusion


def _vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(192).astype(np.float32)
    return v / np.linalg.norm(v)


class EchoFusionTests(unittest.TestCase):
    def test_text_alone_never_suppresses(self):
        fusion = ThreeClueEchoFusion()
        tts_v = _vec(1)
        human_v = _vec(2)
        fusion.mark_tts_spoken("Please sit over here", end_sec=1.0, voice_id="M1", embedding=tts_v)
        d = fusion.evaluate(
            now_sec=4.0,
            tts_active=False,
            chunk_rms=0.08,
            speaker_embedding=human_v,
            asr_text="Please sit over here",
        )
        self.assertFalse(d.suppress)
        self.assertEqual(d.reason, "clean_pass")

    def test_signal_plus_voice_suppresses_echo(self):
        fusion = ThreeClueEchoFusion()
        tts_v = _vec(3)
        echo_v = tts_v * 0.8 + _vec(4) * 0.4
        fusion.mark_tts_spoken("Hello everyone", end_sec=2.0, voice_id="F1", embedding=tts_v)
        d = fusion.evaluate(
            now_sec=2.2,
            tts_active=True,
            chunk_rms=0.07,
            speaker_embedding=echo_v,
            asr_text="Hello everyone",
        )
        self.assertTrue(d.suppress)
        self.assertFalse(d.barge_in)
        self.assertEqual(d.reason, "signal+voice")

    def test_human_barge_in_passes_through(self):
        fusion = ThreeClueEchoFusion()
        tts_v = _vec(5)
        human_v = _vec(6)
        fusion.mark_tts_spoken("The reservation is under Kim", end_sec=5.0, voice_id="M1", embedding=tts_v)
        d = fusion.evaluate(
            now_sec=5.1,
            tts_active=True,
            chunk_rms=0.11,
            speaker_embedding=human_v,
            asr_text="Wait actually change it to six",
        )
        self.assertFalse(d.suppress)
        self.assertTrue(d.barge_in)
        self.assertEqual(d.reason, "barge_in_human")

    def test_voice_plus_text_catches_late_echo_outside_tail(self):
        fusion = ThreeClueEchoFusion()
        tts_v = _vec(7)
        echo_v = tts_v * 0.85 + _vec(8) * 0.35
        fusion.mark_tts_spoken("Next meeting is Thursday", end_sec=1.0, voice_id="M2", embedding=tts_v)
        d = fusion.evaluate(
            now_sec=3.5,
            tts_active=False,
            chunk_rms=0.05,
            speaker_embedding=echo_v,
            asr_text="Next meeting is Thursday",
        )
        self.assertTrue(d.suppress)
        self.assertEqual(d.reason, "voice+text")


if __name__ == "__main__":
    unittest.main()
