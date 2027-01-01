import unittest

import numpy as np

from core.components.mixer import mixers
from core.components.mixer.clearest import best_match
from core.utils.audio import SAMPLING_RATE, MultiChannelAudio, from_pcm_bytes, to_pcm_bytes

CHUNK = SAMPLING_RATE // 5
RNG = np.random.default_rng(5)


def voice(seconds, seed, level=0.1):
    rng = np.random.default_rng(seed)
    n = int(seconds * SAMPLING_RATE)
    syllables = np.repeat(rng.uniform(0.05, 1, n // 2400 + 1), 2400)[:n]
    return (rng.normal(0, level, n) * syllables).astype(np.float32)


def noise(seconds, level=0.001, seed=9):
    return np.random.default_rng(seed).normal(0, level, int(seconds * SAMPLING_RATE)).astype(np.float32)


def mix(mixer, **phones):
    names = tuple(phones)
    rows = np.stack([phones[name] for name in names])
    out = [
        mixer.mix(MultiChannelAudio(names, rows[:, i : i + CHUNK], i / SAMPLING_RATE))
        for i in range(0, rows.shape[1] - CHUNK + 1, CHUNK)
    ]
    return from_pcm_bytes(b"".join(out))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


class ClearestTest(unittest.TestCase):
    def setUp(self):
        self.mixer = mixers.get("clearest")({}, cfg=None)
        self.mixer.start()

    def test_one_phone_passes_through_untouched(self):
        said = voice(0.2, 1)
        sound = MultiChannelAudio(("a",), said[np.newaxis], 0.0)
        self.assertEqual(self.mixer.mix(sound), to_pcm_bytes(said))

    def test_phones_at_one_table_count_once(self):
        said = np.concatenate([noise(1), voice(20, 1)])
        near, far = said + noise(21, seed=2), np.roll(said, 800) * 0.2 + noise(21, seed=3)
        out = mix(self.mixer, far=far, near=near)
        self.assertTrue(self.mixer.hears_same_room("near", {"far"}))
        later = slice(12 * SAMPLING_RATE, 20 * SAMPLING_RATE)
        self.assertLess(rms(out[later] - near[later]), 0.02 * rms(near[later]))

    def test_people_in_different_places_are_both_heard_at_full_level(self):
        a, b = voice(20, 1) + noise(20, seed=2), voice(20, 7) + noise(20, seed=3)
        out = mix(self.mixer, a=a, b=b)
        self.assertFalse(self.mixer.hears_same_room("a", {"b"}))
        later = slice(5 * SAMPLING_RATE, None)
        self.assertLess(rms(out[later] - (a + b)[later]), 0.05 * rms(out[later]))

    def test_a_silent_phone_adds_no_noise(self):
        said = np.concatenate([noise(1), voice(9, 1)])
        out = mix(self.mixer, a=said, b=noise(10, level=0.01))
        later = slice(3 * SAMPLING_RATE, None)
        self.assertLess(rms(out[later] - said[later]), 0.01 * rms(said[later]))

    def test_a_muted_phone_that_sends_zeros_is_never_taken(self):
        said = noise(5) + np.concatenate([noise(1), voice(4, 1)])
        out = mix(self.mixer, muted=np.zeros_like(said), a=said)
        self.assertLess(rms(out[SAMPLING_RATE:] - said[SAMPLING_RATE:]), 1e-4)

    def test_loudness_curves_match_in_spite_of_a_delay(self):
        curve = RNG.normal(size=300)
        self.assertGreater(best_match(curve[10:], curve[:-10]), 0.99)
        self.assertLess(best_match(curve, RNG.normal(size=300)), 0.4)

    def test_a_phone_cut_off_for_a_moment_does_not_take_over(self):
        said = voice(30, 1)
        near, far = said + noise(30, seed=2), 0.1 * said + noise(30, 0.004, seed=3)
        far[int(15.1 * SAMPLING_RATE) : int(15.2 * SAMPLING_RATE)] = 0
        mix(self.mixer, near=near, far=far)
        self.assertGreater(self.mixer._phones["far"].background, -60)
        self.assertEqual(self.mixer._gains, {"near": 1.0, "far": 0.0})

    def test_a_gap_in_one_phone_does_not_split_the_room(self):
        said = voice(30, 1)
        near, far = said + noise(30, seed=2), 0.3 * said + noise(30, seed=3)
        for i in range(0, len(said) - CHUNK + 1, CHUNK):
            away = 15 <= i / SAMPLING_RATE < 17
            names = ("near",) if away else ("near", "far")
            rows = np.stack([phone[i : i + CHUNK] for phone in ((near,) if away else (near, far))])
            self.mixer.mix(MultiChannelAudio(names, rows, i / SAMPLING_RATE))
            if i / SAMPLING_RATE > 10:
                self.assertTrue(self.mixer.hears_same_room("near", {"far"}), i / SAMPLING_RATE)


if __name__ == "__main__":
    unittest.main()
