import unittest
from unittest.mock import patch

import numpy as np

from app.services import coach
from app.services.coach import MicCoach

RATE = 16000


def speech(seconds, level):
    t = np.arange(int(seconds * RATE)) / RATE
    syllables = np.clip(np.sin(2 * np.pi * 4 * t), 0, 1)
    wave = level * syllables * np.sin(2 * np.pi * 180 * t)
    return (np.clip(wave, -1, 1) * 32767).astype("<i2").tobytes()


class MicCoachTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        clock = patch.object(coach.clock, "monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def say(self, mic, seconds, level, frame=3200):
        heard = []
        pcm = speech(seconds, level)
        for i in range(0, len(pcm), frame):
            self.now += frame / 2 / RATE
            hint = mic.hear(pcm[i : i + frame])
            if hint is not None:
                heard.append(hint)
        return heard

    def test_normal_speech_gives_no_hint(self):
        self.assertEqual(self.say(MicCoach(), 20, 0.3), [])

    def test_quiet_speech_is_reported_once_and_cleared_when_it_gets_louder(self):
        mic = MicCoach()
        self.assertEqual(self.say(mic, 12, 0.012), ["move_closer"])
        self.assertEqual(self.say(mic, 12, 0.3), [""])

    def test_clipped_speech_is_reported(self):
        self.assertEqual(self.say(MicCoach(), 10, 8.0), ["audio_clipping"])

    def test_a_short_quiet_moment_is_not_reported(self):
        mic = MicCoach()
        self.assertEqual(self.say(mic, 10, 0.3), [])
        self.assertEqual(self.say(mic, 1.5, 0.012), [])

    def test_each_hint_is_given_only_once(self):
        mic = MicCoach()
        for _ in range(3):
            self.say(mic, 12, 0.012)
            heard = self.say(mic, 12, 0.3)
        self.assertEqual(heard, [])
        self.assertEqual(self.say(mic, 10, 8.0), ["audio_clipping"])

    def test_a_hint_stays_long_enough_to_be_read(self):
        mic = MicCoach()
        while not self.say(mic, 0.2, 0.012):
            pass
        self.assertEqual(self.say(mic, 9, 0.3), [])
        self.assertEqual(self.say(mic, 3, 0.3), [""])

    def test_a_pause_takes_the_hint_away_for_good(self):
        mic = MicCoach()
        self.say(mic, 12, 0.012)
        self.now += 5
        self.assertEqual(self.say(mic, 12, 0.012), [""])

    def test_odd_packet_sizes_give_the_same_answer(self):
        self.assertEqual(self.say(MicCoach(), 12, 0.012, frame=1999), ["move_closer"])

    def test_a_failure_clears_the_hint_and_stays_quiet(self):
        mic = MicCoach()
        self.say(mic, 12, 0.012)
        with patch.object(mic._bus, "observe", side_effect=RuntimeError("broken")):
            with self.assertLogs(coach.log, "ERROR"):
                self.assertEqual(self.say(mic, 2, 0.012), [""])
        self.assertEqual(self.say(mic, 12, 0.012), [])


if __name__ == "__main__":
    unittest.main()
