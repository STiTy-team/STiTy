import unittest
from unittest.mock import patch

import numpy as np

from app.models import audio as module
from app.models.audio import ConversationAudio

RATE = 16000
PIECE = RATE // 10


class LateAudioTests(unittest.TestCase):
    """Two phones send 0.1 s at a time. Sample values give the second the sound was made."""

    def play(self, stall, *, heard_elsewhere=False, quiet=lambda second: False, seconds=12):
        now = 0.0
        room = ConversationAudio()
        room.is_heard_elsewhere = lambda _, others: heard_elsewhere and bool(others)
        chunks, late = [], []
        with patch.object(module.clock, "monotonic", lambda: now):
            room.open_channel("a")
            room.open_channel("b")
            for step in range(seconds * 50):
                now = step / 50
                if step % 5 == 0:
                    value = 1000 + step * 20
                    room.push("a", self.sound(value))
                    late.append(self.sound(1 if quiet(now) else value))
                    if not stall[0] <= now < stall[1]:
                        for pcm in late:
                            room.push("b", pcm)
                        late = []
                while room._seconds_until_due() == 0:
                    chunks.append(room._next_chunk())
        return room, chunks

    def sound(self, value):
        return np.full(PIECE, value, dtype=np.int16).tobytes()

    def made_at(self, chunks, channel):
        """When each 0.1 s that the room heard from a phone was made."""
        out = []
        for chunk in chunks:
            if channel in chunk.channels:
                row = chunk.samples[chunk.channels.index(channel)][:: PIECE]
                out.append([round((x * 32768 - 1000) / 1000, 2) for x in row])
            else:
                out.append([None, None])
        return [t for pair in out for t in pair]

    def test_without_a_stall_both_stay_together(self):
        room, chunks = self.play((0, 0))
        self.assertEqual(self.made_at(chunks, "a"), self.made_at(chunks, "b"))
        self.assertAlmostEqual(room.seconds, 12, delta=0.3)

    def test_old_sound_of_the_same_room_is_not_heard_again(self):
        room, chunks = self.play((4, 6), heard_elsewhere=True)
        self.assertAlmostEqual(room.seconds, 12, delta=0.5)
        a, b = self.made_at(chunks, "a"), self.made_at(chunks, "b")
        self.assertEqual(a, sorted(a))
        for mine, other in zip(a, b):
            self.assertLessEqual(abs(mine - (mine if other is None else other)), 0.11)

    def test_late_words_from_another_place_are_kept_and_never_split_the_others(self):
        room, chunks = self.play((4, 6), quiet=lambda second: second >= 8, seconds=14)
        a, b = self.made_at(chunks, "a"), self.made_at(chunks, "b")
        self.assertNotIn(None, a[:-2])
        spoken = [t for t in b if t is not None and t > -0.5]
        self.assertEqual(spoken, [round(i / 10, 2) for i in range(80)])
        self.assertAlmostEqual(room.seconds, 14, delta=0.5)

    def test_phones_that_stall_together_do_not_cancel_each_other(self):
        now, heard, late = 0.0, {"a": [], "b": [], "c": []}, []
        room = ConversationAudio()
        room.is_heard_elsewhere = lambda _, others: bool(others & {"a", "b"})
        with patch.object(module.clock, "monotonic", lambda: now):
            for channel in heard:
                room.open_channel(channel)
            for step in range(100):
                now = step / 10
                sound = self.sound(1000 + step * 100)
                room.push("c", sound)
                late.append(sound)
                if not 4 <= now < 6:
                    for pcm in late:
                        room.push("a", pcm)
                        room.push("b", pcm)
                    late = []
                while room._seconds_until_due() == 0:
                    chunk = room._next_chunk()
                    for channel, row in zip(chunk.channels, chunk.samples):
                        heard[channel] += [round((x * 32768 - 1000) / 1000, 2) for x in row[::PIECE]]
        for channel in "ab":
            self.assertEqual([t for t in heard[channel] if 3.9 < t < 7], [round(4 + i / 10, 2) for i in range(30)])

    def test_the_silence_that_ends_a_line_is_heard_in_full(self):
        now = 0.0
        room, chunks = ConversationAudio(), []
        with patch.object(module.clock, "monotonic", lambda: now):
            room.open_channel("a")
            room.open_channel("b")
            for _ in range(20):
                now += 0.1
                room.push("b", self.sound(1000))
                while room._seconds_until_due() == 0:
                    chunks.append(room._next_chunk())
            now += 2
            room.push("a", self.sound(1000) * 20)
            room.finish_line("a", bytes(RATE * 3))
            chunks.clear()
            now += 1
            while room._seconds_until_due() == 0:
                chunks.append(room._next_chunk())
        self.assertEqual(sum(not chunk.samples.any() for chunk in chunks), 7)


if __name__ == "__main__":
    unittest.main()
