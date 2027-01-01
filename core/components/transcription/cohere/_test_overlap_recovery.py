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

    def test_transcriber_take_emits_valid_transcribed_record_for_secondary(self):
        from core.components.registry import Transcribed
        from core.components.transcription.cohere.transcriber import CohereTranscriber

        tr = object.__new__(CohereTranscriber)
        tr.language = "ko"
        tr.heard_language = "ko"
        tr.latin_language = "en"
        tr.current_speaker = "S1"
        tr.confirmed = ""
        tr.confirmed_languages = []
        tr.confirmed_speakers = []
        tr.confirmed_scores = []
        tr.confirmed_spans = []
        tr.stream_began = 0.0
        tr.fed_samples = 32000
        tr.decode_step = 0
        tr.out = []
        tr.settings = {"open_languages": True}
        tr._take(
            {
                "final": "",
                "pending": "",
                "language": "ko",
                "secondary": [
                    {"text": "Hello from overlap.", "language": "en", "speaker": "S2", "confidence": -0.05}
                ],
            }
        )
        self.assertEqual(len(tr.out), 1)
        rec = tr.out[0]
        self.assertIsInstance(rec, Transcribed)
        self.assertEqual(rec.original, "Hello from overlap.")
        self.assertEqual(rec.language, "en")
        self.assertEqual(rec.speaker, "S2")
        self.assertEqual(rec.commit_reason, "overlap")
        self.assertAlmostEqual(rec.decision_audio_sec, 2.0, places=2)

    def test_learn_false_never_mints_phantom_speakers(self):
        from core.components.transcription.cohere.speaker import OnlineSpeakerTracker

        tracker = OnlineSpeakerTracker(threshold=0.5)
        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        self.assertEqual(tracker.assign_vector(v1, learn=False), "")
        self.assertEqual(tracker.speaker_count, 0)
        self.assertEqual(tracker.assign_vector(v1, learn=True), "Speaker 1")
        self.assertEqual(tracker.assign_vector(v1, learn=False), "Speaker 1")
        self.assertEqual(tracker.assign_vector(v2, learn=False), "")
        self.assertEqual(tracker.speaker_count, 1)

    def test_overlap_transcribed_preserves_primary_commit_controller(self):
        import asyncio
        from core.components.registry import Transcribed
        from core.pipeline.revising_processor import RevisingTranslationProcessor

        class _FakeTrans:
            def start(self, **_):
                pass

            async def translate(self, text, target_lang, src_lang=None, **_):
                return f"[{target_lang}] {text}", src_lang or "en"

        proc = RevisingTranslationProcessor({"translation": _FakeTrans()}, settings={"context_with_speakers": True})
        proc.start(languages=["ko", "en"], target_lang="ko")
        proc.controller.spoken_tokens = ["On", "Thursdays"]
        proc.controller.last_src = "목요일은 거의 항상"
        ov = Transcribed(
            original="Someone pulled some strings.",
            language="en",
            commit_reason="overlap",
            decision_audio_sec=5.0,
            committed_elapsed_sec=5.1,
            speaker="Speaker 2",
        )
        res = asyncio.run(proc.process(ov))
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].speaker, "Speaker 2")
        self.assertEqual(res[0].commit_reason, "overlap")
        self.assertEqual(proc.controller.spoken_tokens, ["On", "Thursdays"])
        self.assertEqual(proc.controller.last_src, "목요일은 거의 항상")

    def test_recover_echo_bargein_recovers_clean_human_and_rejects_echo_text(self):
        from core.components.echo._test_reference import heard_in_room, voice
        from core.components.echo.reference import to_rate

        spoken = voice(1, seconds=2.0)
        human = voice(5, seconds=2.0)
        echo_tr = heard_in_room(spoken)
        human_tr = heard_in_room(human, seed=3)

        class _BargeSep:
            def __init__(self, tracks):
                self.tracks = tracks

            def separate(self, audio, sample_rate=16000):
                return SeparationResult(tracks=self.tracks, latency_ms=1.0)

        class _BargeModel:
            prompt = staticmethod(lambda lang: [])
            starts_word = staticmethod(lambda i: True)

            def __init__(self, reply_text):
                self.reply_text = reply_text
                self.word_scores = []
                self.speaker = "Speaker 2"
                self.latin_language = "en"
                self.last_speaker_vec = None
                self.last_lang_margin = 0.0

            def hypothesis_in(self, audio, languages, prefix, *_, **__):
                ws = [(w, [i + 1]) for i, w in enumerate(self.reply_text.split())]
                self.word_scores = [(-0.05, 1)] * len(ws)
                return ws, None, "en"

        kw = dict(hop=0.5, poll=0.5, window=20.0, keep=6.0, agreement=3, endpoint_silence=0.0)
        stream = LocalAgreementStream(
            _BargeModel("Wait make it six people please."),
            "ko",
            languages=["ko", "en"],
            overlap_separator=_BargeSep([echo_tr, human_tr]),
            **kw,
        )
        res = stream.recover_echo_bargein(
            echo_tr + human_tr, [to_rate(spoken, 16000)], "The reservation is under Kim Taeho."
        )
        self.assertEqual(res["text"], "Wait make it six people please.")
        self.assertEqual(res["language"], "en")
        self.assertEqual(stream.lang, "ko")

        stream_echo = LocalAgreementStream(
            _BargeModel("The reservation is under Kim Taeho."),
            "ko",
            languages=["ko", "en"],
            overlap_separator=_BargeSep([echo_tr, human_tr]),
            **kw,
        )
        res_echo = stream_echo.recover_echo_bargein(
            echo_tr + human_tr, [to_rate(spoken, 16000)], "The reservation is under Kim Taeho."
        )
        self.assertEqual(res_echo["text"], "")

        stream_pure = LocalAgreementStream(
            _BargeModel("Wait make it six people please."),
            "ko",
            languages=["ko", "en"],
            overlap_separator=_BargeSep([]),
            **kw,
        )
        res_pure = stream_pure.recover_echo_bargein(
            echo_tr, [to_rate(spoken, 16000)], "The reservation is under Kim Taeho."
        )
        self.assertEqual(res_pure["text"], "")


if __name__ == "__main__":
    unittest.main()
