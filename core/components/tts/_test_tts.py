from dataclasses import replace
import unittest

import numpy as np

from core.components.tts.base import (
    crossfade_stitch,
    resample_audio,
    trim_silence,
)
from core.components.tts.supertonic import EDGE_SILENCE_SEC, SupertonicTts, _clip_sec
from core.components.tts.voice_profile import (
    EphemeralVoiceBuffer,
    blend_style_vectors,
    extract_voice_profile,
    select_preset_weights,
)


def _voiced_tone(f0_hz: float, dur_sec: float = 2.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sr * dur_sec), dtype=np.float32) / sr
    sig = sum((1.0 / h) * np.sin(2.0 * np.pi * f0_hz * h * t) for h in range(1, 7))
    return (0.2 * sig / np.max(np.abs(sig))).astype(np.float32)


class TtsUnitTests(unittest.TestCase):
    def test_speed_shortens_the_speech_and_not_the_silence_around_it(self):
        predicted = np.array([1.4, 2.5, 5.0])
        normal, fast = _clip_sec(predicted, 1.0), _clip_sec(predicted, 1.5)
        np.testing.assert_allclose((normal - EDGE_SILENCE_SEC) / (fast - EDGE_SILENCE_SEC), 1.5)
        self.assertTrue(np.all(normal > predicted))
        self.assertGreater(float(_clip_sec(np.array([0.1]), 1.5)[0]), EDGE_SILENCE_SEC)

    def test_trim_adds_the_tail_the_audio_lacks(self):
        audio = np.ones(1000, dtype=np.float32)
        self.assertEqual(trim_silence(audio, 10000, tail_sec=0.25).size, 3500)

    def test_trim_keeps_quiet_sibilant_ending_and_fades_cleanly(self):
        sr = 10000
        speech = np.ones(2000, dtype=np.float32) * 0.5
        sibilant = np.ones(400, dtype=np.float32) * 0.008
        silence = np.zeros(4000, dtype=np.float32)
        audio = np.concatenate([silence[:1000], speech, sibilant, silence])
        out = trim_silence(audio, sr, tail_sec=0.0, lead_sec=0.0)
        self.assertGreaterEqual(out.size, 2400)
        self.assertLess(abs(float(out[-1])), 0.002)

    def test_unfinished_piece_uses_comma_and_shorter_clause_pause(self):
        from core.components.tts.clauses import PAUSE_SEC, split_clauses
        from core.components.tts.supertonic import _UnicodeProcessor

        proc = object.__new__(_UnicodeProcessor)
        proc.indexer = []
        self.assertTrue(proc.preprocess("That contract is still", "en", unfinished=True).endswith(",</en>"))
        self.assertTrue(proc.preprocess("That contract is still", "en", unfinished=False).endswith(".</en>"))
        self.assertTrue(proc.preprocess("That contract is done.", "en", unfinished=True).endswith(".</en>"))
        c_open = split_clauses("That contract is still", unfinished=True)
        c_done = split_clauses("That contract is still", unfinished=False)
        self.assertEqual(c_open[-1].tail_sec, PAUSE_SEC["clause"])
        self.assertEqual(c_done[-1].tail_sec, PAUSE_SEC["sentence"])

    def test_voice_seed_is_deterministic_per_voice(self):
        self.assertEqual(SupertonicTts._voice_seed("F1", None), SupertonicTts._voice_seed("F1", None))
        self.assertNotEqual(SupertonicTts._voice_seed("F1", None), SupertonicTts._voice_seed("M1", None))
        self.assertEqual(SupertonicTts._voice_seed("F1", 123), 123)

    def test_the_last_step_is_computed_without_the_half_that_has_no_text(self):
        calls = []

        class Step:
            def run(self, _, inputs):
                tlen = inputs["text"].shape[-1]
                calls.append((len(inputs["noisy"]), tlen, round(float(inputs["time"][0, 0, 0]), 2)))
                val = 1.0 if tlen > 1 else 0.5
                return [np.full((1, 144, 3), val, dtype=np.float32)]

        tts = SupertonicTts()
        tts._step = Step()
        tts._without = {name: np.zeros((1, 50, 256), np.float32) for name in ("style_key", "no_style_key", "no_style_value")}
        tts._without["no_text"] = np.zeros((1, 256, 1), np.float32)
        noisy, mask = np.zeros((1, 144, 3), np.float32), np.ones((1, 1, 3), np.float32)
        inputs = (np.zeros((1, 256, 7), np.float32), np.zeros((1, 50, 256), np.float32), np.ones((1, 1, 7), np.float32), mask)
        full, plain = (tts._direction(noisy, 0.8, *inputs, is_full) for is_full in (True, False))
        self.assertEqual(calls, [(1, 7, 0.8), (1, 1, 0.8), (1, 7, 0.8)])
        self.assertEqual((float(full[0, 0, 0]), float(plain[0, 0, 0])), (2.5, 1.0))

        calls.clear()
        d0, cached = tts._direction_step(noisy, 0.0, *inputs, "full", None)
        d1, cached = tts._direction_step(noisy, 0.2, *inputs, "reuse", cached)
        d4, _ = tts._direction_step(noisy, 0.8, *inputs, "plain", cached)
        self.assertEqual(calls, [(1, 7, 0.0), (1, 1, 0.0), (1, 7, 0.2), (1, 7, 0.8)])
        self.assertEqual((float(d0[0, 0, 0]), float(d1[0, 0, 0]), float(d4[0, 0, 0])), (2.5, 2.5, 1.0))

    def test_voice_profile_separates_low_and_high_pitch(self):
        male = extract_voice_profile(_voiced_tone(110.0), 16000)
        female = extract_voice_profile(_voiced_tone(220.0), 16000)
        self.assertAlmostEqual(male.f0_median_hz, 110.0, delta=6.0)
        self.assertAlmostEqual(female.f0_median_hz, 220.0, delta=8.0)
        self.assertLess(male.gender_score, female.gender_score)
        mw = select_preset_weights(male, ["M1", "M2", "M3"], ["F1", "F2", "F3"])
        fw = select_preset_weights(female, ["M1", "M2", "M3"], ["F1", "F2", "F3"])
        self.assertTrue(all(k.startswith("M") for k in mw))
        self.assertTrue(all(k.startswith("F") for k in fw))
        self.assertAlmostEqual(sum(mw.values()), 1.0, places=3)
        self.assertAlmostEqual(sum(fw.values()), 1.0, places=3)

    def test_distinct_room_voices_avoid_preset_collisions(self):
        prof = extract_voice_profile(_voiced_tone(125.0), 16000)
        tts = SupertonicTts()
        tts._styles = {
            name: (np.zeros((1, 2, 2), dtype=np.float32), np.zeros((1, 1, 2), dtype=np.float32))
            for name in ("M1", "M2", "M3", "M4", "M5", "F1", "F2")
        }
        _, _, v1 = tts._resolve_style(prof, speaker_id="room1|S1")
        _, _, v2 = tts._resolve_style(prof, speaker_id="room1|S2")
        _, _, v3 = tts._resolve_style(prof, speaker_id="room1|S3")
        primaries = [v.split("+")[0].split(":")[0] for v in (v1, v2, v3)]
        self.assertEqual(len(set(primaries)), 3)
        tts.clear_speakers("room1|S2")
        _, _, v2_again = tts._resolve_style(prof, speaker_id="room1|S2")
        self.assertEqual(v2_again.split("+")[0].split(":")[0], primaries[1])

    def _two_group_tts(self):
        tts = SupertonicTts()
        tts._styles = {
            name: (np.zeros((1, 2, 2), dtype=np.float32), np.zeros((1, 1, 2), dtype=np.float32))
            for name in ("M1", "M2", "F1", "F2")
        }
        return tts

    def _voice(self, tts, hz, seconds):
        profile = replace(extract_voice_profile(_voiced_tone(hz), 16000), voiced_sec=seconds)
        return tts._resolve_style(profile, speaker_id="room|S1")[2]

    def test_a_voice_guessed_from_a_short_sample_is_corrected_once(self):
        tts = self._two_group_tts()
        self.assertTrue(self._voice(tts, 220.0, 1.0).startswith("F"))
        self.assertTrue(self._voice(tts, 110.0, 2.0).startswith("F"))
        corrected = self._voice(tts, 110.0, 4.0)
        self.assertTrue(corrected.startswith("M"))
        self.assertEqual(self._voice(tts, 220.0, 6.0), corrected)

    def test_a_voice_that_a_longer_sample_confirms_never_changes(self):
        tts = self._two_group_tts()
        first = self._voice(tts, 110.0, 1.0)
        self.assertEqual(self._voice(tts, 140.0, 4.0), first)
        self.assertEqual(self._voice(tts, 220.0, 6.0), first)

    def test_a_quiet_speaker_still_has_a_voice_and_noise_has_none(self):
        pauses = np.repeat((np.arange(20) % 4 != 0).astype(np.float32), 1600)
        speech = np.resize(_voiced_tone(110.0), pauses.size) * pauses
        speech = speech * (0.004 / np.sqrt(np.mean(speech**2)))
        profile = extract_voice_profile(speech, 16000)
        self.assertGreater(profile.voiced_sec, 0.4)
        self.assertAlmostEqual(profile.f0_median_hz, 110.0, delta=6.0)
        noise = np.random.default_rng(0).normal(0, 0.003, 32000).astype(np.float32)
        self.assertEqual(extract_voice_profile(noise, 16000).voiced_sec, 0.0)

    def test_blend_style_vectors(self):
        styles = {
            "M1": (np.zeros((1, 2, 2), dtype=np.float32), np.zeros((1, 1, 2), dtype=np.float32)),
            "M2": (np.full((1, 2, 2), 2.0, dtype=np.float32), np.full((1, 1, 2), 4.0, dtype=np.float32)),
        }
        ttl, dp = blend_style_vectors(styles, {"M1": 0.25, "M2": 0.75})
        self.assertAlmostEqual(float(ttl[0, 0, 0]), 1.5, places=4)
        self.assertAlmostEqual(float(dp[0, 0, 0]), 3.0, places=4)

    def test_ephemeral_voice_buffer(self):
        buf = EphemeralVoiceBuffer(sample_rate=16000, max_sec=3.0, max_speakers=2)
        buf.push("S1", np.ones(16000, dtype=np.float32))
        self.assertIsNone(buf.get_clip("S1", min_sec=2.0))
        buf.push("S1", np.ones(24000, dtype=np.float32))
        clip = buf.get_clip("S1", min_sec=2.0)
        self.assertIsNotNone(clip)
        self.assertEqual(clip.size, 40000)
        buf.push("S1", np.ones(20000, dtype=np.float32))
        self.assertLessEqual(buf.get_clip("S1", min_sec=1.0).size, 48000)
        buf.push("S2", np.ones(1000, dtype=np.float32))
        buf.push("S3", np.ones(1000, dtype=np.float32))
        self.assertIsNone(buf.get_clip("S1", min_sec=0.01))
        buf.clear()
        self.assertIsNone(buf.get_clip("S3", min_sec=0.01))

    def test_crossfade_and_resample(self):
        a = np.ones(1000, dtype=np.float32)
        b = np.ones(1000, dtype=np.float32)
        stitched = crossfade_stitch([a, b], sample_rate=22050, crossfade_ms=10.0)
        fade_n = int(round(22050 * 0.01))
        self.assertEqual(stitched.size, 2000 - fade_n)
        self.assertTrue(np.isfinite(stitched).all())
        rs = resample_audio(_voiced_tone(150.0, 0.5, 44100), 44100, 22050)
        self.assertAlmostEqual(rs.size, 11025, delta=5)


if __name__ == "__main__":
    unittest.main()
