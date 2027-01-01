import unittest

import numpy as np

from core.components.echo.reference import (
    EchoDetector,
    heard_in,
    least_heard_stretch,
    pick_non_echo_track,
    to_rate,
)

SR = 16000
TEXT = "The reservation is under Kim and there are five of us"


def voice(seed: int, seconds: float = 3.0, rate: int = SR) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    syllables = np.repeat(rng.uniform(0.0, 1.0, int(seconds * 5) + 1) > 0.35, rate // 5)[:n]
    spectrum = np.fft.rfft(rng.standard_normal(n))
    hz = np.fft.rfftfreq(n, 1 / rate)
    spectrum[(hz < 200) | (hz > 3800)] = 0
    x = np.fft.irfft(spectrum, n) * syllables
    return (0.1 * x / np.abs(x).max()).astype(np.float32)


def heard_in_room(x: np.ndarray, before: float = 0.2, gain: float = 0.3, seed: int = 9) -> np.ndarray:
    rng = np.random.default_rng(seed)
    room = np.zeros(int(0.15 * SR), np.float32)
    room[0] = 1.0
    room[1:] += 0.02 * rng.standard_normal(room.size - 1) * np.exp(-np.arange(1, room.size) / (0.04 * SR))
    size = x.size + room.size
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(room, size), size) * gain
    y = np.concatenate([np.zeros(int(before * SR)), y, np.zeros(int(0.2 * SR))])
    return (y + 0.0005 * rng.standard_normal(y.size)).astype(np.float32)


class EchoDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = EchoDetector()
        self.spoken = voice(1)
        self.detector.note_spoken(TEXT, self.spoken, SR, 10.0, "Speaker 1")

    def judge(self, text, audio, start=11.0):
        return self.detector.is_echo(text, audio, start, start + audio.size / SR)

    def test_own_speech_heard_back_is_echo(self):
        d = self.judge("The reservation is under Kim and there are 5 of us", heard_in_room(self.spoken))
        self.assertTrue(d.is_echo)
        self.assertEqual((d.reason, d.speaker, d.spoken_text), ("echo", "Speaker 1", TEXT))

    def test_part_of_the_utterance_is_echo(self):
        d = self.judge("there are five of us", heard_in_room(self.spoken[-int(1.5 * SR) :]), start=13.0)
        self.assertEqual(d.reason, "echo")

    def test_audio_sent_at_another_rate_still_matches(self):
        detector = EchoDetector()
        tone = voice(2, rate=24000)
        detector.note_spoken(TEXT, tone, 24000, 10.0)
        heard = heard_in_room(np.interp(np.arange(3 * SR) * 1.5, np.arange(tone.size), tone))
        self.assertTrue(detector.is_echo(TEXT, heard, 10.5, 14.0).is_echo)

    def test_speech_played_faster_is_echo_once_the_detector_knows_what_was_left_out(self):
        step = SR // 50
        jumps = np.random.default_rng(4).integers(-80, 80, 400)
        starts = [max(0, int(i * step * 1.26 + jumps[i])) for i in range(int(2.9 * SR / step / 1.26))]
        played = np.concatenate([*(self.spoken[s : s + step] for s in starts), self.spoken[starts[-1] + step :]])
        detector = EchoDetector()
        detector.note_spoken(TEXT, self.spoken, SR, 10.0, key=("phone", "7", 0))
        heard = heard_in_room(played)
        unaware = detector.is_echo(TEXT, heard, 11.0, 14.0)
        cuts = (step / SR, [s / SR for s in starts], self.spoken.size / SR)
        detector.note_played_faster(("another phone", "7", 0), *cuts)
        self.assertEqual(detector.is_echo(TEXT, heard, 11.0, 14.0), unaware)
        detector.note_played_faster(("phone", "7", 0), *cuts)
        aware = detector.is_echo(TEXT, heard, 11.0, 14.0)
        self.assertTrue(aware.is_echo)
        self.assertGreater(aware.audio_match, 2 * unaware.audio_match)

    def test_cuts_longer_than_the_speech_are_ignored(self):
        self.detector.note_spoken(TEXT, self.spoken, SR, 10.0, key=("p", "1", 0))
        self.detector.note_played_faster(("p", "1", 0), 1.0, [0.0] * 5000, 3.0)
        self.assertEqual(self.detector._spoken[-1].audio.size, 24000)

    def test_person_repeating_the_same_words_is_kept(self):
        d = self.judge(TEXT, heard_in_room(voice(3)))
        self.assertFalse(d.is_echo)
        self.assertEqual(d.reason, "not_our_audio")

    def test_person_repeating_right_after_the_echo_is_kept(self):
        line = np.concatenate([heard_in_room(self.spoken[-SR:]), heard_in_room(voice(3))])
        d = self.judge(TEXT, line, start=13.0)
        self.assertEqual(d.reason, "someone_else_speaks")

    def test_person_talking_over_the_echo_is_kept_when_their_words_are_heard(self):
        line = heard_in_room(self.spoken) + heard_in_room(voice(4))
        d = self.judge("Wait, please change it to six people instead", line)
        self.assertFalse(d.is_echo)
        self.assertIn(d.reason, ("other_words", "someone_else_speaks"))

    def test_a_few_words_said_over_a_long_echo_are_kept(self):
        d = self.judge(f"{TEXT} wait make it six please", heard_in_room(self.spoken))
        self.assertEqual(d.reason, "other_words")

    def test_same_audio_long_after_it_was_sent_is_not_searched_for(self):
        self.assertEqual(self.judge(TEXT, heard_in_room(self.spoken), start=60.0).reason, "nothing_spoken")

    def test_queued_clauses_are_expected_one_after_another(self):
        detector = EchoDetector(max_delay_sec=1.0)
        clauses = [voice(10 + i) for i in range(4)]
        for i, clause in enumerate(clauses):
            detector.note_spoken(f"clause number {i}", clause, SR, 5.0)
        d = detector.is_echo("clause number 3", heard_in_room(clauses[3]), 14.0, 17.5)
        self.assertTrue(d.is_echo)
        self.assertEqual(d.spoken_text, "clause number 3")

    def test_nothing_spoken_silence_and_short_lines_are_kept(self):
        self.assertEqual(EchoDetector().is_echo("hi", self.spoken, 0.0, 3.0).reason, "nothing_spoken")
        self.assertFalse(self.judge(TEXT, np.zeros(SR, np.float32)).is_echo)
        self.assertEqual(self.judge("hi", np.zeros(100, np.float32)).reason, "too_short")
        self.assertFalse(self.judge("", heard_in_room(self.spoken)).is_echo)

    def test_clear_forgets_what_was_spoken(self):
        self.detector.clear()
        self.assertEqual(self.judge(TEXT, heard_in_room(self.spoken)).reason, "nothing_spoken")


class HelperTests(unittest.TestCase):
    def test_heard_in_finds_a_stretch_and_counts_mistakes(self):
        self.assertEqual(heard_in("underkim", "thereservationisunderkim"), 1.0)
        self.assertAlmostEqual(heard_in("underkem", "thereservationisunderkim"), 7 / 8)
        self.assertEqual(heard_in("", "abc"), 0.0)

    def test_a_few_foreign_words_inside_a_long_echo_are_noticed(self):
        spoken = "thereservationisunderkimandtherearefiveofus"
        heard = spoken[:24] + "waitmakeitsixplease" + spoken[24:]
        self.assertGreater(heard_in(heard, spoken), 0.5)
        self.assertLess(least_heard_stretch(heard, spoken), 0.5)
        self.assertEqual(least_heard_stretch(spoken, spoken), 1.0)

    def test_to_rate_keeps_length_and_loudness(self):
        x = np.sin(2 * np.pi * 440 * np.arange(24000) / 24000).astype(np.float32)
        y = to_rate(x, 24000)
        self.assertEqual(y.size, 8000)
        self.assertAlmostEqual(float(np.std(y)), float(np.std(x)), places=2)

    def test_pick_non_echo_track_selects_clean_human_and_rejects_pure_echo(self):
        spoken = voice(1)
        human = voice(5)
        ref8 = [to_rate(spoken, SR)]
        echo_tr = heard_in_room(spoken)
        human_tr = heard_in_room(human, seed=3)
        clean, echo_s, clean_s = pick_non_echo_track([echo_tr, human_tr], ref8, SR)
        self.assertIsNotNone(clean)
        self.assertTrue(np.array_equal(clean, human_tr))
        self.assertGreater(echo_s, 15.0)
        self.assertLess(clean_s, 18.0)
        none_tr, _, _ = pick_non_echo_track([echo_tr, echo_tr * 0.8], ref8, SR)
        self.assertIsNone(none_tr)
        quiet_tr, _, _ = pick_non_echo_track([echo_tr, human_tr * 0.01], ref8, SR)
        self.assertIsNone(quiet_tr)

    def test_matching_references_returns_active_window_audio(self):
        detector = EchoDetector()
        spoken = voice(2)
        detector.note_spoken(TEXT, spoken, SR, 10.0)
        refs, text = detector.matching_references(11.0, 14.0)
        self.assertEqual(len(refs), 1)
        self.assertEqual(text, TEXT)
        self.assertEqual(detector.matching_references(40.0, 44.0), ([], ""))


if __name__ == "__main__":
    unittest.main()
