import asyncio
import unittest
from types import SimpleNamespace

from core.components.transcription.cohere.transcriber import CohereTranscriber

SECOND = b"\x00" * 32000
OPEN = "Aye, what are you"


def hear(*steps, vad=True):
    """Each step is (final words, open words, seconds since a voice was heard); returns what each step showed."""

    async def run():
        cfg = SimpleNamespace(stity=SimpleNamespace(commit=SimpleNamespace(enable_dot_commit=True)))
        t = CohereTranscriber(CohereTranscriber.validate({"model": "m", "min_commit_words": 2}), cfg=cfg)
        detector = SimpleNamespace(consumed=0, voiced_until=0.0)
        t.start(languages=["en"], vad=detector if vad else None)
        left, out = list(steps), []

        async def send(op, payload):
            final, pending, silence = left.pop(0) if op == b"A" else ("", "", 9.0)
            detector.consumed += len(SECOND) // 2
            detector.voiced_until = detector.consumed / 16000 - silence
            return {"final": final, "pending": pending, "language": "en", "spans": []}

        t._send = send
        for _ in steps:
            out.append([x.original if x.type == "transcribed" else x.text for x in await t.transcribe(SECOND)])
        out.append([x.original if x.type == "transcribed" else x.text for x in await t.finish()])
        return out

    return asyncio.run(run())


class GoneWordsTest(unittest.TestCase):
    def test_words_that_come_back_never_leave_the_screen(self):
        self.assertEqual(
            hear(("", OPEN, 0), ("", "", 0), ("", f"{OPEN} saying", 0))[:3], [[OPEN], [], [f"{OPEN} saying"]]
        )

    def test_they_are_cleared_before_other_words(self):
        self.assertEqual(hear(("", OPEN, 0), ("", "", 0), ("", "Toute modification", 0))[2], ["", "Toute modification"])
        self.assertEqual(hear(("", OPEN, 0), ("", "", 0), ("We won.", "", 0))[2], ["", "We won."])

    def test_they_are_cleared_when_the_voice_stops_and_at_the_end(self):
        self.assertEqual(hear(("", OPEN, 0), ("", "", 0), ("", "", 0.4))[1:3], [[], [""]])
        self.assertEqual(hear(("", OPEN, 0), ("", "", 0))[1:], [[], [""]])

    def test_without_a_voice_and_for_short_words_they_are_cleared_at_once(self):
        self.assertEqual(hear(("", OPEN, 0), ("", "", 0.4))[1], [""])
        self.assertEqual(hear(("", "Thank you.", 0), ("", "", 0))[1], [""])
        self.assertEqual(hear(("", OPEN, 0), ("", "", 0), vad=False)[1], [""])

    def test_a_finished_line_clears_the_open_one(self):
        self.assertEqual(hear(("", OPEN, 0), (f"{OPEN} saying?", "", 0))[1], [f"{OPEN} saying?", ""])


if __name__ == "__main__":
    unittest.main()
