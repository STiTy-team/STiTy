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
