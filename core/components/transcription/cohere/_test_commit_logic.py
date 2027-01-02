import asyncio
import unittest
from types import SimpleNamespace

import numpy as np

from core.components.telemetry.acoustic import AcousticTelemetryBus
from core.components.transcription.cohere.transcriber import CohereTranscriber, seconds
from core.components.transcription.cohere.worker import (
    ENCODER_FRAME_SAMPLES,
    SR,
    LocalAgreementStream,
    is_fatal_cuda_error,
    snap_grid,
    trailing_silence,
)
from core.pipeline.commit_controller import CommitController


class _FakeModel:
    latin_language = ""
    prompt = staticmethod(lambda lang: [])

    def __init__(self, hearings, spans_fn=None):
        self.hearings = list(hearings)
        self.spans_fn = spans_fn
        self.vocabulary = {}
        self.calls = 0

    def id_of(self, piece):
        return self.vocabulary.setdefault(piece, len(self.vocabulary))

    def starts_word(self, i):
        return True

    def hypothesis_in(self, audio, languages, forced, *_args, **_kwargs):
        idx = min(self.calls, len(self.hearings) - 1)
        self.calls += 1
        text = self.hearings[idx]
        if not text:
            self.word_scores = []
            return [], ("align", None), "en"
        words = [(w, [self.id_of(w)]) for w in text.split()]
        words = words[len(forced) :]
        self.word_scores = [(-0.05, 1)] * len(words)
        return words, ("align", None), "en"

    def align(self, texts, alignment, lang):
        if self.spans_fn is not None:
            return self.spans_fn(texts)
        return [(i * 0.5, i * 0.5 + 0.4) for i in range(len(texts))]


class CommitLogicTest(unittest.TestCase):
    def test_trim_keeps_agreement_history_and_snaps_to_80ms_grid(self):
        model = _FakeModel(
            [
                "a b c d",
                "a b c d e",
                "a b c d e f",
                "a b c d e f g",
                "a b c d e f g h",
            ],
            spans_fn=lambda texts: [(i * 1.11, i * 1.11 + 0.4) for i in range(len(texts))],
        )
        s = LocalAgreementStream(
            model, None, hop=0.5, poll=0.5, window=2.0, keep=0.5, agreement=3,
            endpoint_silence=0.0, languages=["en"],
        )
        s.in_window = [("old1", [model.id_of("old1")]), ("old2", [model.id_of("old2")])]
        s.history = [[("e", [model.id_of("e")])], [("e", [model.id_of("e")]), ("f", [model.id_of("f")])]]
        s.audio = np.zeros(int(3.0 * SR), dtype=np.float32)
        s._trim(("align", None), int(3.0 * SR), 3.0)
        self.assertGreater(s.cut, 0)
        self.assertEqual(s.cut % ENCODER_FRAME_SAMPLES, 0)
        self.assertEqual(len(s.history), 2)
        self.assertEqual(snap_grid(1300, 0), 1280)
        self.assertEqual(snap_grid(100, 1280), 1280)

    def test_single_empty_decode_does_not_reset_agreement_or_clear_partial(self):
        model = _FakeModel(
            [
                "we met at noon",
                "we met at noon today",
                "",
                "we met at noon today",
            ]
        )
        s = LocalAgreementStream(
            model, None, hop=0.5, poll=0.5, window=20.0, keep=6.0, agreement=3,
            endpoint_silence=0.0, languages=["en"],
        )
        s.feed(np.zeros(SR // 2, np.float32))
        s.feed(np.zeros(SR // 2, np.float32))
        self.assertEqual(s.final_text(), "")
        s.feed(np.zeros(SR // 2, np.float32))
        self.assertIn("we met at noon", s.partial_text())
        s.feed(np.zeros(SR // 2, np.float32))
        self.assertEqual(s.final_text(), "we met at")

    def test_two_consecutive_empty_decodes_clear_partial(self):
        model = _FakeModel(["we met at noon", "", ""])
        s = LocalAgreementStream(
            model, None, hop=0.5, poll=0.5, window=20.0, keep=6.0, agreement=3,
            endpoint_silence=0.0, languages=["en"],
        )
        s.feed(np.zeros(SR // 2, np.float32))
        s.feed(np.zeros(SR // 2, np.float32))
        self.assertTrue(s.partial_text())
        s.feed(np.zeros(SR // 2, np.float32))
        self.assertEqual(s.partial_text(), "")

    def test_transient_empty_reply_while_speaking_keeps_unsettled_audio(self):
        async def run():
            cfg = SimpleNamespace(stity=SimpleNamespace(commit=SimpleNamespace(enable_dot_commit=True)))
            t = CohereTranscriber(CohereTranscriber.validate({"model": "m", "min_commit_words": 2}), cfg=cfg)
            detector = SimpleNamespace(consumed=0, voiced_until=0.0)
            t.start(languages=["en"], vad=detector)
            replies = [
                {"final": "", "pending": "Aye what are you", "language": "en", "spans": []},
                {"final": "", "pending": "", "language": "en", "spans": []},
            ]

            async def send(op, payload):
                if op == b"S":
                    return {"final": "", "pending": "", "language": "en"}
                detector.consumed += 3 * SR
                detector.voiced_until = detector.consumed / SR
                return replies.pop(0)

            t._send = send
            await t.transcribe(b"\x01\x00" * (3 * SR))
            await t.transcribe(b"\x01\x00" * (3 * SR))
            return len(t.unsettled), t.words_gone

        unsettled_len, words_gone = asyncio.run(run())
        self.assertTrue(words_gone)
        self.assertEqual(unsettled_len, seconds(6.0))

    def test_trailing_silence_ignores_muted_zeros_in_noise_floor(self):
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(int(1.0 * SR)) * 0.01).astype(np.float32)
        speech = (rng.standard_normal(int(0.6 * SR)) * 0.25).astype(np.float32)
        muted = np.zeros(int(0.6 * SR), dtype=np.float32)
        audio = np.concatenate([noise, speech, noise, muted])
        sil = trailing_silence(audio)
        self.assertGreater(sil, 1.4)

    def test_acoustic_telemetry_ignores_muted_frames_for_noise_floor(self):
        bus = AcousticTelemetryBus(sample_rate=SR)
        rng = np.random.default_rng(1)
        room = (rng.standard_normal(SR) * 0.01).astype(np.float32)
        tel1 = bus.observe(room, vad_active=False)
        tel2 = bus.observe(np.zeros(SR, dtype=np.float32), vad_active=False)
        self.assertAlmostEqual(tel1.noise_floor_db, tel2.noise_floor_db, delta=0.1)
        self.assertGreater(tel2.noise_floor_db, -55.0)

    def test_feed_whole_decodes_short_audio_in_one_pass(self):
        model = _FakeModel(["hello world from whole decode"])
        s = LocalAgreementStream(
            model, None, hop=0.5, poll=0.5, window=20.0, keep=6.0, agreement=3,
            endpoint_silence=0.0, languages=["en"],
        )
        out = s.feed_whole(np.zeros(int(5.0 * SR), np.float32))
        self.assertEqual(out, "hello world from whole decode")
        self.assertEqual(model.calls, 1)

    def test_commit_controller_forget_draft_preserves_spoken_tokens(self):
        ctrl = CommitController({"force_prefix": True, "agree_k": 2, "min_emit_words": 2})
        ctrl.spoken_tokens = ["We", "met"]
        ctrl.last_src = "우리 만났어요"
        ctrl.last_draft_text = "at noon"
        ctrl.drafts = [["at", "noon"]]
        ctrl.forget_draft()
        self.assertEqual(ctrl.spoken_tokens, ["We", "met"])
        self.assertEqual(ctrl.last_src, "")
        self.assertEqual(ctrl.last_draft_text, "")
        self.assertEqual(ctrl.drafts, [])

    def test_fatal_cuda_error_classification(self):
        self.assertTrue(is_fatal_cuda_error(RuntimeError("CUDA error: an illegal memory access was encountered")))
        self.assertTrue(is_fatal_cuda_error(RuntimeError("CUDA error: device-side assert triggered")))
        self.assertFalse(is_fatal_cuda_error(RuntimeError("CUDA out of memory")))
        self.assertFalse(is_fatal_cuda_error(ValueError("bad audio")))

    def test_flat_audio_skips_fast_encode(self):
        from core.components.transcription.cohere.worker import CohereModel

        called = []

        class _FakeFast:
            _fbank_mel = object()
            last_fbank_std = 0.15

            def extract_features(self, audio):
                return np.zeros((1, 50, 128), dtype=np.float32), np.ones((1, 50), dtype=bool)

            def encode(self, *args, **kwargs):
                called.append(True)
                raise AssertionError("encode must not run on flat audio")

        m = object.__new__(CohereModel)
        m.fast_engine = _FakeFast()
        m._spk_pool = None
        words, align, lang = m._fast_hypothesis_in(np.zeros(16000, dtype=np.float32), ["en", "ko"], [], False)
        self.assertEqual((words, align, lang), ([], None, None))
        self.assertEqual(called, [])


if __name__ == "__main__":
    unittest.main()
