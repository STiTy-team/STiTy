import asyncio
import unittest
from types import SimpleNamespace

import numpy as np

from core.components.transcription.cohere.transcriber import CohereTranscriber
from core.components.transcription.cohere.worker import SR, LocalAgreementStream

SECOND = b"\x00" * 32000


class Voice:
    def __init__(self, *windows):
        self.voiced_windows = windows or None


def hear(replies, vad, limit=0.25):
    async def run():
        settings = {"model": "m", "min_commit_words": 2, "min_voiced_sec": limit}
        cfg = SimpleNamespace(stity=SimpleNamespace(commit=SimpleNamespace(enable_dot_commit=True)))
        t = CohereTranscriber(CohereTranscriber.validate(settings), cfg=cfg)
        t.start(languages=["en"], vad=vad)
        left = list(replies)

        async def send(op, payload):
            final, pending, spans = left.pop(0) if op == b"A" else ("", "", [])
            return {"final": final, "pending": pending, "language": "en", "spans": spans}

        t._send = send
        out = []
        for _ in replies:
            out += await t.transcribe(SECOND)
        out += await t.finish()
        return t, out

    return asyncio.run(run())


def lines(out):
    return [x.original for x in out if x.type == "transcribed"]


def shown(out):
    return [x.text for x in out if x.type == "partial"]


class UnvoicedLineTest(unittest.TestCase):
    thanks = [("Thank you.", "", [[0.2, 0.4], [0.4, 0.6]])]

    def test_a_line_said_over_no_voice_is_dropped(self):
        t, out = hear(self.thanks, Voice((5.0, 5.1)))
        self.assertEqual((lines(out), t.lines_dropped), ([], 1))

    def test_the_same_words_are_kept_when_somebody_says_them(self):
        t, out = hear(self.thanks, Voice((0.25, 0.55)))
        self.assertEqual((lines(out), t.lines_dropped), (["Thank you."], 0))

    def test_it_is_off_by_default_and_without_a_detector_or_word_times(self):
        self.assertEqual(CohereTranscriber.validate({})["min_voiced_sec"], 0.0)
        self.assertEqual(lines(hear(self.thanks, Voice((5.0, 5.1)), limit=0.0)[1]), ["Thank you."])
        self.assertEqual(lines(hear(self.thanks, Voice())[1]), ["Thank you."])
        self.assertEqual(lines(hear(self.thanks, None)[1]), ["Thank you."])
        self.assertEqual(lines(hear([("Thank you.", "", [])], Voice((5.0, 5.1)))[1]), ["Thank you."])

    def test_word_times_count_from_where_the_worker_stream_began(self):
        replies = [("", "", []), ("Thank you.", "", [[1.2, 1.4], [1.4, 1.6]])]
        self.assertEqual(lines(hear(replies, Voice((1.2, 1.6)))[1]), ["Thank you."])

    def test_words_over_no_voice_are_not_shown_before_the_line_ends(self):
        replies = [("", "Thank", []), ("Thank you.", "", [[0.2, 0.4], [0.4, 0.6]])]
        self.assertEqual([text for text in shown(hear(replies, Voice((5.0, 5.1)))[1]) if text], [])
        self.assertIn("Thank", shown(hear(replies, Voice((0.0, 0.5)))[1]))

    def test_a_real_line_before_it_stays(self):
        spans = [[0.1, 0.3], [0.3, 0.6]]
        replies = [("We won.", "", spans), ("Thank you.", "", [[1.2, 1.4], [1.4, 1.6]])]
        self.assertEqual(lines(hear(replies, Voice((0.1, 0.6)))[1]), ["We won."])


class WordTimesTest(unittest.TestCase):
    def test_new_words_carry_their_times_in_the_stream(self):
        s = LocalAgreementStream(
            SimpleNamespace(prompt=lambda lang: [], starts_word=lambda i: i != 9), None, hop=0.5, poll=0.5,
            window=20.0, keep=6.0, agreement=3, endpoint_silence=0.0,
        )
        s.audio, s.cut = np.zeros(0, np.float32), 2 * SR
        s._add_final([("Yes", [1]), (".", [9])], [(-0.1, 1), (-0.1, 1)], [(0.5, 0.8), (0.8, 0.8)])
        s._add_final([("No", [2])], [(-0.2, 1)])
        self.assertEqual(s.new_words(), {"scores": [(-0.2, 2), (-0.2, 1)], "spans": [(2.5, 2.8), None]})
        self.assertEqual(s.new_words(), {"scores": [], "spans": []})


if __name__ == "__main__":
    unittest.main()
