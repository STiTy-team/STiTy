import unittest

import numpy as np

from core.components.telemetry.acoustic import AcousticTelemetryBus, vad_gated_quiet_level


def _tone(amp: float, dur: float = 1.0, freq: float = 220.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


class AcousticTelemetryTests(unittest.TestCase):
    def test_quiet_persistence_and_hint(self):
        bus = AcousticTelemetryBus(persist_chunks=2, quiet_dbfs=-32.0)
        quiet_speech = _tone(0.01, 0.5)
        t1 = bus.observe(quiet_speech, vad_active=True)
        self.assertFalse(t1.quiet_alert)
        self.assertLess(t1.voiced_rms_db, -32.0)
        t2 = bus.observe(quiet_speech, vad_active=True)
        self.assertTrue(t2.quiet_alert)
        self.assertEqual(t2.coach_hint, "move_closer")

    def test_a_long_quiet_spell_is_forgotten_within_a_few_chunks(self):
        bus = AcousticTelemetryBus(persist_chunks=3)
        for _ in range(500):
            bus.observe(_tone(0.01, 0.2), vad_active=True)
        self.assertEqual(bus.latest.coach_hint, "move_closer")
        for _ in range(4):
            bus.observe(_tone(0.3, 0.2), vad_active=True)
        self.assertEqual(bus.latest.coach_hint, "")

    def test_silence_never_triggers_alerts_or_gain(self):
        bus = AcousticTelemetryBus(persist_chunks=1)
        sil = np.zeros(8000, dtype=np.float32)
        t = bus.observe(sil, vad_active=False)
        self.assertFalse(t.quiet_alert)
        self.assertFalse(t.noisy_alert)
        self.assertEqual(t.coach_hint, "")
        leveled = vad_gated_quiet_level(sil, vad_active=False, voiced_rms_db=-50.0)
        self.assertTrue(np.array_equal(leveled, sil))

    def test_clipping_and_noisy_alerts(self):
        bus = AcousticTelemetryBus(persist_chunks=2, noisy_snr_db=8.0)
        clipped = np.clip(_tone(1.5, 0.5), -1.0, 1.0)
        tc = bus.observe(clipped, vad_active=True)
        self.assertTrue(tc.clipping_alert)
        self.assertEqual(tc.coach_hint, "audio_clipping")

        rng = np.random.default_rng(7)
        bus.reset()
        noisy = (0.08 * rng.standard_normal(8000) + _tone(0.06, 0.5)).astype(np.float32)
        bus.observe(noisy, vad_active=True)
        tn = bus.observe(noisy, vad_active=True)
        self.assertTrue(tn.noisy_alert)
        self.assertEqual(tn.coach_hint, "high_noise")

    def test_vad_gated_quiet_level_caps_gain_and_leaves_normal_intact(self):
        normal = _tone(0.15, 0.5)
        out_n = vad_gated_quiet_level(normal, vad_active=True, voiced_rms_db=-20.0)
        self.assertTrue(np.array_equal(out_n, normal))
        quiet = _tone(0.008, 0.5)
        out_q = vad_gated_quiet_level(quiet, vad_active=True, voiced_rms_db=-45.0, max_gain_db=12.0)
        ratio = float(np.sqrt(np.mean(out_q * out_q)) / np.sqrt(np.mean(quiet * quiet)))
        self.assertAlmostEqual(ratio, 10.0 ** (12.0 / 20.0), places=2)


if __name__ == "__main__":
    unittest.main()
