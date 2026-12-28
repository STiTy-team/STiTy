import asyncio
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from core.components.transcription.cohere.transcriber import CohereTranscriber
from core.components.transcription.cohere.worker import SR, LocalAgreementStream
from core.components.vad.base import Heard
from core.pipeline import stages
from core.utils.audio import MultiChannelAudio

SECOND = b"\x00" * 32000


def room(said, seconds=8, quiet=(), deaf=()):
    windows = []
    for i in range(seconds * 10):
        at = i / 10 + 0.05
        within = lambda spans: any(start <= at < end for start, end in spans)
        level = -45.0 if within(quiet) else -20.0 if within(said) else -60.0
        windows.append(Heard(i / 10, (i + 1) / 10, within(said) and not within(deaf), level))
    return SimpleNamespace(heard=windows)


def words(text, start, sec=0.2):
    return text, "", [[start + sec * i, start + sec * (i + 1)] for i in range(len(text.split()))]


def hear(replies, vad, limit=0.25, own_voice=lambda second: True):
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
        for second in range(len(replies)):
            t.over_own_voice = own_voice(second)
            out += await t.transcribe(SECOND)
        out += await t.finish()
        return t, out

    return asyncio.run(run())


def lines(out):
    return [x.original for x in out if x.type == "transcribed"]


def shown(out):
    return [x.text for x in out if x.type == "partial"]


TALK = [words("We won.", 0.1), words("They lost.", 1.1), words("What luck.", 2.1)]
TALKED = [(0.1, 0.5), (1.1, 1.5), (2.1, 2.5)]
SAID = ["We won.", "They lost.", "What luck."]


class UnvoicedLineTest(unittest.TestCase):
    thanks = [*TALK, words("Thank you.", 3.2)]

    def test_a_quiet_line_over_no_voice_is_dropped(self):
        t, out = hear(self.thanks, room(TALKED, quiet=[(3.2, 3.6)]))
        self.assertEqual((lines(out), t.lines_dropped), (SAID, 1))

    def test_the_same_words_are_kept_when_somebody_says_them_however_quietly(self):
        said = [*TALKED, (3.2, 3.6)]
        self.assertEqual(lines(hear(self.thanks, room(said))[1]), [*SAID, "Thank you."])
        self.assertEqual(lines(hear(self.thanks, room(said, quiet=[(3.2, 3.6)]))[1]), [*SAID, "Thank you."])

    def test_a_line_as_loud_as_the_others_is_kept_when_the_detector_misses_it(self):
        t, out = hear(self.thanks, room([*TALKED, (3.2, 3.6)], deaf=[(3.0, 4.0)]))
        self.assertEqual((lines(out), t.lines_dropped), ([*SAID, "Thank you."], 0))

    def test_nothing_is_dropped_or_held_back_while_our_own_voice_is_silent(self):
        replies = [*TALK, ("", "Thank", []), words("Thank you.", 3.2)]
        vad = room(TALKED, quiet=[(3.2, 3.6)])
        for own_voice in (lambda second: False, lambda second: second < 2):
            t, out = hear(replies, vad, own_voice=own_voice)
            self.assertEqual((lines(out), t.lines_dropped), ([*SAID, "Thank you."], 0))
            self.assertIn("Thank", shown(out))

    def test_a_long_line_is_kept(self):
        long = words("This took me more than two seconds to say.", 3.0, sec=0.3)
        vad = room(TALKED, quiet=[(3.0, 6.0)])
        self.assertEqual(lines(hear([*TALK, long], vad)[1]), [*SAID, long[0]])

    def test_the_first_lines_are_kept_because_there_is_nothing_to_compare_with(self):
        self.assertEqual(lines(hear([words("Thank you.", 0.2)], room([]))[1]), ["Thank you."])

    def test_it_is_off_by_default_and_without_a_detector_or_word_times(self):
        self.assertEqual(CohereTranscriber.validate({})["min_voiced_sec"], 0.0)
        vad, every = room(TALKED), [*SAID, "Thank you."]
        self.assertEqual(lines(hear(self.thanks, vad, limit=0.0)[1]), every)
        self.assertEqual(lines(hear(self.thanks, SimpleNamespace(heard=None))[1]), every)
        self.assertEqual(lines(hear(self.thanks, None)[1]), every)
        self.assertEqual(lines(hear([*TALK, ("Thank you.", "", [])], vad)[1]), every)

    def test_word_times_count_from_where_the_worker_stream_began(self):
        t, _ = hear(TALK, room(TALKED))
        t.fed_samples = 5 * SR
        asyncio.run(t._open_stream(SECOND))
        self.assertEqual(t.stream_began, 4.0)

    def test_words_over_no_voice_are_not_shown_before_the_line_ends(self):
        replies = [*TALK, ("", "Thank", []), words("Thank you.", 3.2)]
        self.assertNotIn("Thank", shown(hear(replies, room(TALKED))[1]))
        self.assertIn("Thank", shown(hear(replies, room([*TALKED, (3.2, 3.6)]))[1]))


class OwnVoiceTest(unittest.TestCase):
    def test_the_recognizer_is_told_for_every_chunk_whether_our_voice_is_heard(self):
        told = []

        class Recognizer:
            async def transcribe(self, audio):
                told.append(self.over_own_voice)
                return []

        parts = {"mixer": SimpleNamespace(mix=lambda audio: SECOND), "transcription": Recognizer()}
        for over in (True, False):
            audio = replace(MultiChannelAudio.mono(SECOND), over_own_voice=over)
            asyncio.run(stages.listen(parts, audio))
        self.assertEqual(told, [True, False])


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
