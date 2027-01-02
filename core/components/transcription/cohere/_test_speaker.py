import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.components.transcription.cohere.speaker import (
    CamPlusEmbedder,
    DEFAULT_SPEAKER_MODEL,
    OnlineSpeakerTracker,
    apply_language_prior,
    logprob_margin,
    voiced_slice,
)


class OnlineSpeakerTrackerTest(unittest.TestCase):
    def test_clusters_two_speakers_and_applies_language_prior_safely(self):
        tracker = OnlineSpeakerTracker(threshold=0.5, max_speakers=4, learn_margin=4.0)
        v1a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v1b = np.array([0.96, 0.28, 0.0, 0.0], dtype=np.float32)
        v2a = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        v2b = np.array([0.0, 0.0, 0.96, 0.28], dtype=np.float32)

        self.assertEqual(tracker.assign_vector(v1a, lang="ko", lang_margin=6.0), "Speaker 1")
        self.assertEqual(tracker.assign_vector(v2a, lang="en", lang_margin=6.0), "Speaker 2")
        self.assertEqual(tracker.assign_vector(v1b, lang="ja", lang_margin=1.0), "Speaker 1")
        self.assertEqual(tracker.assign_vector(v2b, lang="en", lang_margin=5.0), "Speaker 2")
        self.assertEqual(tracker.speaker_count, 2)

        noisy_lp = {"ko": -1.2, "ja": -1.0, "en": -3.0}
        adj, label = tracker.score_logprobs(v1b, noisy_lp, weight=1.0)
        self.assertEqual(label, "Speaker 1")
        self.assertGreater(adj["ko"], adj["ja"])

        clear_switch_lp = {"ko": -8.0, "en": -0.2, "ja": -9.0}
        adj_sw, _ = tracker.score_logprobs(v1b, clear_switch_lp, weight=1.0)
        self.assertGreater(adj_sw["en"], adj_sw["ko"])

    def test_it_tells_how_well_the_two_nearest_voices_matched(self):
        tracker = OnlineSpeakerTracker(threshold=0.5)
        one, two = np.array([1.0, 0.0], np.float32), np.array([0.0, 1.0], np.float32)
        tracker.assign_vector(one)
        self.assertEqual(tracker.last_scores, [])
        tracker.assign_vector(two)
        self.assertEqual(tracker.last_scores, [0.0])
        tracker.assign_vector(np.array([0.8, 0.6], np.float32), learn=False)
        self.assertEqual(tracker.last_scores, [0.8, 0.6])
        tracker.assign_vector(None)
        self.assertEqual(tracker.last_scores, [])

    def test_a_half_sure_match_gets_the_label_but_teaches_the_voice_nothing(self):
        tracker = OnlineSpeakerTracker()
        known = np.array([1.0, 0.0], np.float32)

        def voice(likeness):
            return np.array([likeness, np.sqrt(1 - likeness**2)], np.float32)

        self.assertEqual(tracker.assign_vector(known), "Speaker 1")
        self.assertEqual(tracker.assign_vector(voice(0.41)), "Speaker 1")
        tracker.assign_vector(known, learn=False)
        self.assertEqual(tracker.last_scores, [1.0])
        self.assertEqual(tracker.assign_vector(voice(0.34)), "Speaker 1")
        self.assertEqual(tracker.speaker_count, 1)
        tracker.assign_vector(known, learn=False)
        self.assertEqual(tracker.last_scores, [1.0])
        self.assertEqual(tracker.assign_vector(voice(0.60)), "Speaker 1")
        tracker.assign_vector(known, learn=False)
        self.assertLess(tracker.last_scores[0], 1.0)
        self.assertEqual(tracker.assign_vector(np.array([0.0, -1.0], np.float32)), "Speaker 2")

    def test_bounded_prior_capacity_guard_and_non_finite_safety(self):
        bounded = apply_language_prior({"ko": -8.0, "en": -0.2}, {"ko": 500}, weight=1.0)
        self.assertGreater(bounded["en"], bounded["ko"])

        tracker = OnlineSpeakerTracker(threshold=0.5, max_speakers=1, learn_margin=4.0)
        v1 = np.array([1.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0], dtype=np.float32)
        self.assertEqual(tracker.assign_vector(v1, lang="ko", lang_margin=6.0), "Speaker 1")
        tracker.assign_vector(v2, lang="en", lang_margin=8.0)
        _, counts = tracker.match_vector(v1)
        self.assertEqual(counts, {"ko": 1})

        self.assertEqual(tracker.assign_vector(np.array([np.nan, 1.0], dtype=np.float32)), "")
        bad_audio = np.concatenate([np.full(16000, np.inf, dtype=np.float32), np.full(16000, 0.2, dtype=np.float32)])
        self.assertEqual(len(voiced_slice(bad_audio)), 16000)

    def test_the_ninth_voice_still_gets_its_own_label(self):
        tracker = OnlineSpeakerTracker()
        labels = [tracker.assign_vector(voice) for voice in np.eye(20, dtype=np.float32)]
        self.assertEqual(labels, [f"Speaker {number}" for number in range(1, 21)])

    def test_voiced_slice_and_margin_helpers(self):
        sil = np.zeros(16000, dtype=np.float32)
        tone = np.full(16000, 0.2, dtype=np.float32)
        out = voiced_slice(np.concatenate([sil, tone, sil]))
        self.assertEqual(len(out), 16000)
        self.assertEqual(len(voiced_slice(sil)), 0)
        quiet_speech = np.concatenate([np.full(16000, 0.001, dtype=np.float32), np.full(16000, 0.006, dtype=np.float32)])
        self.assertEqual(len(voiced_slice(quiet_speech)), 16000)
        rng = np.random.default_rng(1)
        hvac = (0.01 * np.sin(2 * np.pi * 60 * np.arange(48000) / 16000) + rng.normal(0, 0.008, 48000)).astype(np.float32)
        self.assertEqual(len(voiced_slice(hvac)), 0)
        self.assertAlmostEqual(logprob_margin({"ko": -0.5, "en": -4.5, "ja": -8.0}), 4.0)
        self.assertEqual(apply_language_prior({"ko": -1.0}, {}, 1.0), {"ko": -1.0})

    def test_graceful_fallback_when_onnx_missing(self):
        emb = CamPlusEmbedder("/nonexistent/missing.onnx")
        self.assertIsNone(emb.embed(np.full(32000, 0.1, dtype=np.float32)))

    def test_camplus_embedder_separates_real_audio_if_cached(self):
        if not DEFAULT_SPEAKER_MODEL.is_file():
            self.skipTest("CAM++ ONNX not cached")
        emb = CamPlusEmbedder()
        rng = np.random.default_rng(0)
        v = emb.embed((rng.standard_normal(32000) * 0.1).astype(np.float32))
        self.assertIsNotNone(v)
        self.assertEqual(v.shape, (192,))
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=4)


class GapTest(unittest.TestCase):
    def test_hearing_a_gap_again_keeps_the_voice_of_the_words_around_it(self):
        from core.components.transcription.cohere.worker import LocalAgreementStream

        voice, other = np.ones(4, np.float32), np.zeros(4, np.float32)
        model = SimpleNamespace(last_speaker_vec=voice, word_scores=[])

        def hear(*_):
            model.last_speaker_vec = other
            return [], "", "en"

        model.hypothesis_in = hear
        session = object.__new__(LocalAgreementStream)
        session.model, session.in_window, session.recover_gap = model, [], 1.5
        session.latin_language, session.languages, session.num_beams = "en", ["en"], 1
        session._join = lambda words: " ".join(text for text, _ in words)
        words = [(" hello", [1])]
        filled, _, _ = session._fill_gaps(
            np.zeros(48000, np.float32), words, 1, [(-0.1, 1)], None, [(2.0, 2.5)]
        )
        self.assertEqual(filled, words)
        self.assertIs(model.last_speaker_vec, voice)


if __name__ == "__main__":
    unittest.main()
