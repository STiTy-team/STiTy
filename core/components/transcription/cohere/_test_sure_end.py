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
            model.beam2_words = beam2[: len(words)] if beam2 is not None else [w for w, _ in words]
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
