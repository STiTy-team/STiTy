import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.components.transcription.cohere.transcriber import CohereTranscriber, singing

SR = 16000


def second_of(number):
    return np.full(SR, number * 1000, np.int16).tobytes()


def hear(replies, last=("", [])):
    judged = []

    def score(audio):
        judged.append((len(audio) / SR, round(float(audio[0]) * 32.768), round(float(audio[-1]) * 32.768)))
        return len(judged) / 10

    async def run():
        cfg = SimpleNamespace(stity=SimpleNamespace(commit=SimpleNamespace(enable_dot_commit=True)))
        t = CohereTranscriber(CohereTranscriber.validate({"model": "m", "min_commit_words": 2}), cfg=cfg)
        t.start(languages=["en"])
        t.over_own_voice = False
        left = list(replies)

        async def send(op, payload):
            final, spans = left.pop(0) if op == b"A" else last if op == b"F" else ("", [])
            return {"final": final, "pending": "", "language": "en", "spans": spans}

        t._send = send
        out = []
        for number in range(len(replies)):
            out += await t.transcribe(second_of(number))
        return out + await t.finish()

    with patch.object(singing.detector, "score", score):
        out = asyncio.run(run())
    return [(x.original, x.singing) for x in out if x.type == "transcribed"], judged


class SingingTest(unittest.TestCase):
    def test_each_line_is_judged_by_its_own_audio(self):
        quiet = ("", [])
        lines, judged = hear([quiet] * 7 + [("Oh my star.", [[4.0, 5.0], [5.0, 6.0], [6.0, 8.0]])])
        self.assertEqual(lines, [("Oh my star.", 0.1)])
        self.assertEqual(judged, [(4.0, 4, 7)])

    def test_a_short_line_hears_the_seconds_before_it(self):
        _, judged = hear([("", [])] * 7 + [("My star.", [[7.0, 7.5], [7.5, 8.0]])])
        self.assertEqual(judged, [(3.0, 5, 7)])

    def test_two_lines_that_end_together_are_judged_apart(self):
        text = "Oh my star. In the"
        spans = [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0], [5.0, 6.0]]
        lines, judged = hear([("", [])] * 7 + [(text, spans)], last=("sky.", [[6.0, 8.0]]))
        self.assertEqual(lines, [("Oh my star.", 0.1), ("In the sky.", 0.2)])
        self.assertEqual(judged, [(3.0, 1, 3), (4.0, 4, 7)])

    def test_a_line_without_word_times_is_judged_up_to_now(self):
        _, judged = hear([("", []), ("My star.", [])])
        self.assertEqual(judged, [(2.0, 0, 1)])


if __name__ == "__main__":
    unittest.main()
