import re
import unittest

import numpy as np

from core.components.transcription.cohere.worker import SR, LocalAgreementStream


class Model:
    latin_language = ""
    prompt = staticmethod(lambda lang: [])

    def __init__(self, hearings, score):
        self.hearings, self.score, self.vocabulary, self.heard = hearings, score, {}, 0

    def id_of(self, piece):
        return self.vocabulary.setdefault(piece, len(self.vocabulary))

    def starts_word(self, i):
        return next(p for p, k in self.vocabulary.items() if k == i) not in ".?"

    def hypothesis_in(self, audio, languages, forced, *_):
        text = self.hearings[min(self.heard, len(self.hearings) - 1)]
        self.heard += 1
        words = [(p, [self.id_of(p)]) for w in text.split() for p in re.findall(r"[^.?]+|[.?]", w)]
        words = words[len(forced):]
        self.word_scores = [(self.score, 1)] * len(words)
        return words, None, "en"


def confirmed(hearings, score=-0.05, sure_end=-0.1):
    s = LocalAgreementStream(
        Model(hearings, score), None, hop=0.5, poll=0.5, window=20.0, keep=6.0, agreement=3,
        endpoint_silence=0.0, languages=["en", "ko"], sure_end=sure_end,
    )
    for _ in hearings:
        s.feed(np.zeros(SR // 2, np.float32))
    return s.final_text()


class SureEndTest(unittest.TestCase):
    twice = ["We met at noon. Then", "We met at noon. Then we"]

    def test_a_finished_sentence_is_confirmed_on_its_second_hearing(self):
        self.assertEqual(confirmed(self.twice), "We met at noon.")

    def test_it_is_off_by_default_and_waits_for_the_third(self):
        self.assertEqual(confirmed(self.twice, sure_end=None), "")

    def test_it_waits_when_unsure(self):
        self.assertEqual(confirmed(self.twice, score=-0.4), "")

    def test_it_waits_until_the_speaker_goes_on(self):
        self.assertEqual(confirmed(["We met at noon.", "We met at noon."]), "")

    def test_it_waits_when_the_two_hearings_differ(self):
        self.assertEqual(confirmed(["We met at moon. Then", "We met at noon. Then"]), "")

    def test_nothing_is_said_twice_afterwards(self):
        heard = [*self.twice, "We met at noon. Then we ate.", "We met at noon. Then we ate. It", "We met at noon. Then we ate. It was"]
        self.assertEqual(confirmed(heard), "We met at noon. Then we ate.")


class SureEndMarginTest(unittest.TestCase):
    twice = ["We met at noon. Then", "We met at noon. Then we"]

    def run_stream(self, hearings, margins, beam2, limit=1.5):
        model = Model(hearings, -0.05)
        orig = model.hypothesis_in

        def wrapped(*args):
            words, align, lang = orig(*args)
            model.word_margins = margins[: len(words)]
            model.beam2_words = list(beam2) if beam2 is not None else [w for w, _ in words]
            return words, align, lang

        model.hypothesis_in = wrapped
        s = LocalAgreementStream(
            model, None, hop=0.5, poll=0.5, window=20.0, keep=6.0, agreement=3,
            endpoint_silence=0.0, languages=["en", "ko"], sure_end_margin=limit,
        )
        for _ in hearings:
            s.feed(np.zeros(SR // 2, np.float32))
        return s.final_text()

    def test_confirms_on_second_hearing_when_min_margin_and_beam2_agree(self):
        self.assertEqual(self.run_stream(self.twice, [3.0] * 10, None), "We met at noon.")

    def test_off_by_default(self):
        self.assertEqual(self.run_stream(self.twice, [3.0] * 10, None, limit=None), "")

    def test_holds_when_weakest_token_margin_is_low(self):
        self.assertEqual(self.run_stream(self.twice, [4.0, 4.0, 0.8, 4.0, 4.0, 4.0], None), "")

    def test_holds_when_beam2_disagrees(self):
        self.assertEqual(self.run_stream(self.twice, [3.0] * 10, ["We", "met", "at", "moon", ".", "Then"]), "")

    def test_holds_when_digits_are_present(self):
        digits = ["Call 010. Then", "Call 010. Then we"]
        self.assertEqual(self.run_stream(digits, [5.0] * 10, None), "")


class EarlySpeakSignalTest(unittest.TestCase):
    def run_stream(self, hearings, beam2=None, *, early_speak=True, audio=None):
        model = Model(hearings, -0.05)
        orig = model.hypothesis_in

        def wrapped(*args):
            words, align, lang = orig(*args)
            model.word_margins = [0.5] * len(words)
            model.beam2_words = list(beam2) if beam2 is not None else [w for w, _ in words]
            return words, align, lang

        model.hypothesis_in = wrapped
        s = LocalAgreementStream(
            model, None, hop=0.5, poll=0.5, window=20.0, keep=6.0, agreement=3,
            endpoint_silence=0.0, languages=["en", "ko"], early_speak=early_speak,
        )
        chunks = audio if audio is not None else [np.zeros(SR // 2, np.float32)] * len(hearings)
        ready = []
        for chunk in chunks:
            s.feed(chunk)
            ready.append(s.ready_end_text)
        return s.final_text(), ready, s.step_count

    def test_signals_ready_end_without_changing_asr_final_text(self):
        twice = ["We met at noon. Then", "We met at noon. Then we"]
        final_on, ready_on, steps = self.run_stream(twice, early_speak=True)
        final_off, ready_off, _ = self.run_stream(twice, early_speak=False)
        self.assertEqual(final_on, final_off)
        self.assertEqual(final_on, "")
        self.assertEqual(ready_off, ["", ""])
        self.assertEqual(ready_on, ["", "We met at noon."])
        self.assertEqual(steps, 2)

    def test_turn_end_requires_trailing_silence_and_non_connective(self):
        loud = np.full(SR // 2, 0.2, dtype=np.float32)
        sil = np.zeros(SR // 2, dtype=np.float32)
        _, ready_loud, _ = self.run_stream(["We met at noon.", "We met at noon."], audio=[loud, loud])
        self.assertEqual(ready_loud, ["", ""])
        _, ready_sil, _ = self.run_stream(
            ["We met at noon.", "We met at noon."],
            audio=[loud, sil],
        )
        self.assertEqual(ready_sil, ["", "We met at noon."])
        _, ready_conn, _ = self.run_stream(
            ["어제 카페에 갔는데.", "어제 카페에 갔는데."],
            audio=[loud, sil],
        )
        self.assertEqual(ready_conn, ["", ""])

    def test_holds_on_beam2_disagreement_or_digits(self):
        _, r_b2, _ = self.run_stream(["We met at noon. Then", "We met at noon. Then we"], beam2=["We", "met", "at", "moon", ".", "Then"])
        self.assertEqual(r_b2, ["", ""])
        _, r_dig, _ = self.run_stream(["Call 010. Then", "Call 010. Then we"])
        self.assertEqual(r_dig, ["", ""])


class SureMidAndEolEdgeTest(unittest.TestCase):
    def _run(
        self,
        hearings,
        *,
        margins=None,
        beam2=None,
        sure_mid_margin=None,
        eol_edge_sec=0.0,
        sure_end_margin=1.5,
        spans_end=0.4,
        allow_finished_digits=False,
    ):
        model = Model(hearings, -0.05)
        orig = model.hypothesis_in

        def wrapped(*args, **kwargs):
            words, _, lang = orig(*args[:3])
            model.word_margins = (margins if margins is not None else [3.0] * len(words))[: len(words)]
            model.beam2_words = list(beam2) if beam2 is not None else [w for w, _ in words]
            return words, ("fake_align", None), lang

        def fake_align(texts, alignment, lang):
            return [(0.0, spans_end) for _ in texts]

        model.hypothesis_in = wrapped
        model.align = fake_align
        s = LocalAgreementStream(
            model,
            None,
            hop=0.5,
            poll=0.5,
            window=20.0,
            keep=6.0,
            agreement=3,
            endpoint_silence=0.0,
            languages=["en", "ko"],
            sure_end_margin=sure_end_margin,
            sure_mid_margin=sure_mid_margin,
            eol_edge_sec=eol_edge_sec,
            allow_finished_digits=allow_finished_digits,
        )
        for _ in hearings:
            s.feed(np.zeros(SR // 2, np.float32))
        return s.final_text()

    def test_sure_mid_margin_confirms_high_margin_prefix_on_second_hearing(self):
        hearings = ["We met at noon today", "We met at noon today and"]
        self.assertEqual(self._run(hearings, sure_mid_margin=None), "")
        self.assertEqual(self._run(hearings, sure_mid_margin=2.0), "We met at noon")

    def test_sure_mid_margin_stops_at_low_margin_and_digits(self):
        hearings = ["We met 010 noon today", "We met 010 noon today and"]
        self.assertEqual(self._run(hearings, sure_mid_margin=2.0), "We met")
        hearings2 = ["We met at noon today", "We met at noon today and"]
        self.assertEqual(
            self._run(hearings2, margins=[3.0, 3.0, 1.2, 3.0, 3.0, 3.0], sure_mid_margin=2.0),
            "We met",
        )

    def test_sure_mid_margin_works_without_beam2_for_speculative_decode(self):
        hearings = ["We met at noon today", "We met at noon today and"]
        self.assertEqual(self._run(hearings, beam2=[], sure_mid_margin=2.0), "We met at noon")

    def test_eol_edge_confirms_finished_sentence_away_from_audio_edge(self):
        hearings = ["We met at noon.", "We met at noon."]
        self.assertEqual(self._run(hearings, eol_edge_sec=0.0, spans_end=0.5), "")
        self.assertEqual(self._run(hearings, eol_edge_sec=0.3, spans_end=0.5), "We met at noon.")

    def test_eol_edge_holds_when_too_close_to_edge_or_too_short_or_connective(self):
        hearings = ["We met at noon.", "We met at noon."]
        self.assertEqual(self._run(hearings, eol_edge_sec=0.3, spans_end=0.85), "")
        self.assertEqual(self._run(["Wait wait.", "Wait wait."], eol_edge_sec=0.3, spans_end=0.4), "")
        self.assertEqual(
            self._run(["어제 카페에 갔는데.", "어제 카페에 갔는데."], eol_edge_sec=0.3, spans_end=0.4),
            "",
        )
        self.assertEqual(
            self._run(["Call 010 now.", "Call 010 now."], eol_edge_sec=0.3, spans_end=0.4),
            "",
        )
        self.assertEqual(
            self._run(hearings, beam2=["We", "met", "at", "moon", "."], eol_edge_sec=0.3, spans_end=0.4),
            "",
        )
        self.assertEqual(
            self._run(hearings, beam2=["We", "met", "at", "noon", ".", "And"], eol_edge_sec=0.3, spans_end=0.4),
            "",
        )

    def test_allow_finished_digits_unlocks_completed_numbers_but_blocks_trailing_digits(self):
        from core.components.transcription.cohere.worker import CohereModel

        self.assertEqual(
            self._run(["Call 010 now.", "Call 010 now."], eol_edge_sec=0.3, spans_end=0.4, allow_finished_digits=False),
            "",
        )
        self.assertEqual(
            self._run(["Call 010 now.", "Call 010 now."], eol_edge_sec=0.3, spans_end=0.4, allow_finished_digits=True),
            "Call 010 now.",
        )
        self.assertEqual(
            self._run(["Call me 010.", "Call me 010."], eol_edge_sec=0.3, spans_end=0.4, allow_finished_digits=True),
            "",
        )
        words = [("Call", [1]), ("010.", [2]), ("Then", [3])]
        self.assertFalse(CohereModel._might_early_end(words, words, allow_finished_digits=False))
        self.assertTrue(CohereModel._might_early_end(words, words, allow_finished_digits=True))
        eol_digit = [("Call", [1]), ("010.", [2])]
        self.assertFalse(CohereModel._might_early_end(eol_digit, eol_digit, allow_finished_digits=True))
