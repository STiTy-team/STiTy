from dataclasses import replace
import asyncio
import unittest

import numpy as np

from core.components.tts.base import (
    SynthesisResult,
    TtsBackend,
    crossfade_stitch,
    resample_audio,
    trim_silence,
)
from core.components.tts.openvoice import linear_magnitude_spectrogram
from core.components.tts.supertonic import EDGE_SILENCE_SEC, SupertonicTts, _clip_sec
from core.components.tts.voice_profile import (
    EphemeralVoiceBuffer,
    blend_style_vectors,
    extract_voice_profile,
    select_preset_weights,
)
from core.components.tts.worker import CpuTtsWorker, TtsJob, backlog_speed


class _FakeBackend(TtsBackend):
    def __init__(self):
        self.calls = []

    def synthesize(self, text, *, lang="en", speed=1.0, profile=None, ref_audio=None, ref_sr=16000, speaker_id=""):
        self.calls.append((text, lang, speed, profile is not None, ref_audio is not None, speaker_id))
        wav = np.full(2205, 0.25, dtype=np.float32)
        return SynthesisResult(wav, 22050, 0.1, "M1", ref_audio is not None, 0.05, 5.0)


def _voiced_tone(f0_hz: float, dur_sec: float = 2.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sr * dur_sec), dtype=np.float32) / sr
    sig = sum((1.0 / h) * np.sin(2.0 * np.pi * f0_hz * h * t) for h in range(1, 7))
    return (0.2 * sig / np.max(np.abs(sig))).astype(np.float32)


class _FakeConverter:
    def extract_embedding(self, audio, sample_rate):
        return np.zeros((1, 256, 1), dtype=np.float32)

    def convert(self, src_audio, src_sr, **_):
        self.received = src_audio
        return src_audio + 0.03, src_sr


class TtsUnitTests(unittest.TestCase):
    def test_speed_shortens_the_speech_and_not_the_silence_around_it(self):
        predicted = np.array([1.4, 2.5, 5.0])
        normal, fast = _clip_sec(predicted, 1.0), _clip_sec(predicted, 1.5)
        np.testing.assert_allclose((normal - EDGE_SILENCE_SEC) / (fast - EDGE_SILENCE_SEC), 1.5)
        self.assertTrue(np.all(normal > predicted))
        self.assertGreater(float(_clip_sec(np.array([0.1]), 1.5)[0]), EDGE_SILENCE_SEC)

    def test_converter_noise_does_not_hide_the_silence_to_trim(self):
        silence = np.zeros(20000, dtype=np.float32)
        converter = _FakeConverter()
        tts = SupertonicTts(converter=converter)
        tts._loaded = True
        tts.sample_rate = 10000
        tts._resolve_style = lambda *_: (None, None, "F1")
        tts._infer_chunk = lambda *_: np.concatenate([silence, np.ones(5000, dtype=np.float32), silence])
        result = tts.synthesize("Hello.", ref_audio=np.ones(32000, dtype=np.float32))
        self.assertTrue(result.cloned)
        self.assertEqual(converter.received.size, 400 + 5000 + 400)
        trimmed = trim_silence(result.audio, result.sample_rate, tail_sec=0.25)
        self.assertEqual(trimmed.size, 400 + 5000 + 400 + 2500)

    def test_trim_adds_the_tail_the_audio_lacks(self):
        audio = np.ones(1000, dtype=np.float32)
        self.assertEqual(trim_silence(audio, 10000, tail_sec=0.25).size, 3500)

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

    def test_crossfade_and_resample_and_spec(self):
        a = np.ones(1000, dtype=np.float32)
        b = np.ones(1000, dtype=np.float32)
        stitched = crossfade_stitch([a, b], sample_rate=22050, crossfade_ms=10.0)
        fade_n = int(round(22050 * 0.01))
        self.assertEqual(stitched.size, 2000 - fade_n)
        self.assertTrue(np.isfinite(stitched).all())
        rs = resample_audio(_voiced_tone(150.0, 0.5, 44100), 44100, 22050)
        self.assertAlmostEqual(rs.size, 11025, delta=5)
        spec = linear_magnitude_spectrogram(_voiced_tone(180.0, 0.5, 16000), 16000)
        self.assertEqual(spec.shape[0], 513)
        self.assertGreater(spec.shape[1], 20)

    def test_worker_queue_prefetch_cancel_and_speed_ladder(self):
        self.assertEqual(backlog_speed(0), 1.0)
        self.assertEqual(backlog_speed(3), 1.3)
        self.assertEqual(backlog_speed(9), 1.3)
        fake = _FakeBackend()
        worker = CpuTtsWorker(fake, max_queue=2, use_voice_cloning=True)
        worker.observe_speaker_audio("S1", _voiced_tone(130.0, 2.5, 16000), 16000)
        pref = worker.prefetch_sync("hello", "en", "S1")
        self.assertIsNotNone(pref)
        self.assertTrue(pref.cloned)
        worker.enqueue(TtsJob("1", "hello", "en", "S1"))
        res = asyncio.run(worker.synthesize_next())
        self.assertIsNotNone(res)
        self.assertEqual(len(fake.calls), 1)
        worker.enqueue(TtsJob("2", "world", "en", "S1"))
        worker.cancel_all()
        self.assertIsNone(asyncio.run(worker.synthesize_next()))


if __name__ == "__main__":
    unittest.main()
