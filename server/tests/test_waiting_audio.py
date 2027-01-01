import asyncio
import unittest
from unittest.mock import patch

import numpy as np

from core.components.registry import Transcribed

from app.models.audio import MAX_WAITING_SEC, VOICE_TAIL_SEC, ConversationAudio
from app.models.conversation import Conversation, Inbox, Participant
from app.services.conversation import workers
from app.services.metrics import WaterfallMetrics

RATE = 16000


def tone(seconds, value):
    return (np.ones(int(seconds * RATE), dtype=np.int16) * value).tobytes()


async def hear(audio):
    audio.end()
    return np.concatenate([chunk.samples[0] async for chunk in audio.chunks()])


class AudioTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dropped = []
        self.audio = ConversationAudio(on_drop=self.dropped.append)
        self.audio.open_channel("a")

    async def test_a_stall_below_the_cap_loses_nothing(self):
        for i in range(MAX_WAITING_SEC * 10):
            self.audio.push("a", tone(0.1, i + 1))
        self.assertEqual(self.audio.waiting_seconds, MAX_WAITING_SEC)
        heard = await hear(self.audio)
        self.assertEqual(self.dropped, [])
        self.assertEqual(len(heard), MAX_WAITING_SEC * RATE)
        self.assertEqual(len(np.unique(heard)), MAX_WAITING_SEC * 10)

    async def test_past_the_cap_the_oldest_goes_and_is_counted(self):
        self.audio.push("a", tone(MAX_WAITING_SEC, 1000))
        self.audio.push("a", tone(2.5, 2000))
        self.assertEqual(self.audio.waiting_seconds, MAX_WAITING_SEC)
        self.assertEqual(sum(self.dropped), 2.5)
        heard = await hear(self.audio)
        self.assertEqual(int((heard > 0.05).sum()), int(2.5 * RATE))

    async def test_one_huge_message_keeps_its_end(self):
        self.audio.push("a", tone(60, 1000) + tone(1, 2000))
        self.assertEqual((self.audio.waiting_seconds, sum(self.dropped)), (MAX_WAITING_SEC, 31))
        self.assertGreater((await hear(self.audio))[-1], 0.05)

    async def over_voice(self):
        self.audio.end()
        return [chunk.start async for chunk in self.audio.chunks() if chunk.over_own_voice]

    async def test_audio_is_marked_while_our_voice_is_heard_and_shortly_after(self):
        self.audio.push("a", tone(2, 1))
        self.audio.note_voice("p", 1.0)
        self.audio.note_voice("p", 0.5)
        self.audio.push("a", tone(6, 1))
        marked = await self.over_voice()
        self.assertEqual(marked[0], 0)
        self.assertAlmostEqual(marked[-1], 2 + 1.5 + VOICE_TAIL_SEC, delta=0.21)

    async def test_two_listeners_hear_their_voices_at_the_same_time(self):
        self.audio.note_voice("p", 1.0)
        self.audio.note_voice("q", 1.0)
        self.audio.push("a", tone(6, 1))
        self.assertAlmostEqual((await self.over_voice())[-1], 1 + VOICE_TAIL_SEC, delta=0.21)

    async def test_without_our_voice_nothing_is_marked(self):
        self.audio.push("a", tone(3, 1))
        self.assertEqual(await self.over_voice(), [])

    async def test_each_person_has_their_own_cap(self):
        self.audio.open_channel("b")
        self.audio.push("a", tone(MAX_WAITING_SEC + 5, 1))
        self.audio.push("b", tone(3, 1))
        self.assertEqual(self.dropped, [5.0])


class Recognizer:
    parts: dict = {}

    def __init__(self, delay=0.0):
        self.delay, self.heard, self.closed = delay, 0, False

    def start(self, **_):
        pass

    async def process(self, chunk):
        await asyncio.sleep(self.delay)
        self.heard += 1
        return []

    async def finish(self):
        return [Transcribed("end", "ko", "finish", 1.0, 0.0)]

    async def close(self):
        self.closed = True


class RecognizerTests(unittest.IsolatedAsyncioTestCase):
    def room(self, recognizer):
        room = Conversation("ROOM", audio=ConversationAudio())
        person = Participant(id="p", inbox=Inbox(), lang="ko", target_lang="en")
        room.add(person)
        failed = []
        room.transcription_worker = workers.TranscriptionWorker(
            room, recognizer, on_fail=lambda: failed.append(1)
        )
        room.open_channel(person)
        return room, person, failed

    async def test_the_last_person_leaving_discards_what_waits(self):
        recognizer = Recognizer(delay=0.01)
        room, person, _ = self.room(recognizer)
        room.push_audio(person, tone(20, 1))
        await asyncio.sleep(0.03)
        await workers.close_workers(room.remove(person))
        self.assertLess(recognizer.heard, 10)
        self.assertTrue(recognizer.closed)

    async def test_someone_else_still_there_keeps_it(self):
        recognizer = Recognizer()
        room, person, _ = self.room(recognizer)
        room.add(Participant(id="q", inbox=Inbox(), lang="ko", target_lang="en"))
        room.push_audio(person, tone(4, 1))
        await workers.close_workers(room.remove(person))
        self.assertEqual(recognizer.heard, 20)

    async def test_dropped_audio_is_counted(self):
        metrics = WaterfallMetrics()
        with patch.object(workers, "METRICS", metrics):
            room, person, _ = self.room(Recognizer(delay=1))
            room.push_audio(person, tone(MAX_WAITING_SEC + 1.5, 1))
        self.assertIn("stity_audio_dropped_ms_total 1500", metrics.render_prometheus())
        room.audio.discard()

    async def test_a_stuck_recognizer_shows_and_does_not_hold_the_end(self):
        with patch.object(workers, "RECOGNIZER_STALL_SEC", 0.05):
            room, person, _ = self.room(Recognizer(delay=30))
            room.push_audio(person, tone(1, 1))
            await asyncio.sleep(0.1)
            worker = room.transcription_worker
            self.assertEqual(worker.state, workers.WorkerState.STALLED)
            self.assertEqual(workers.worker_health([room])["recognizers_stalled"], 1)
            await asyncio.wait_for(worker.close(), 1)

    async def test_a_slow_recognizer_that_goes_on_is_heard_to_its_end(self):
        with patch.object(workers, "RECOGNIZER_STALL_SEC", 0.08):
            recognizer = Recognizer(delay=0.03)
            room, person, _ = self.room(recognizer)
            room.push_audio(person, tone(2, 1))
            await room.transcription_worker.close()
        self.assertEqual(recognizer.heard, 10)

    async def test_a_recognizer_that_cannot_start_closes_the_room(self):
        recognizer = Recognizer()
        recognizer.start = lambda **_: 1 / 0
        room, _, failed = self.room(recognizer)
        await room.transcription_worker.close()
        self.assertEqual((failed, recognizer.closed), ([1], True))

    async def test_a_recognizer_that_fails_for_a_moment_keeps_the_room(self):
        recognizer = Recognizer()
        hear, tries = recognizer.process, iter([1, 1, 0, 0, 1])

        async def process(chunk):
            if next(tries, 0):
                raise OSError("gone")
            return await hear(chunk)

        recognizer.process = process
        with patch.object(workers, "RECOGNIZER_RETRY_SEC", 0.01):
            room, person, failed = self.room(recognizer)
            room.push_audio(person, tone(2, 1))
            await room.transcription_worker.close()
        self.assertEqual((failed, recognizer.heard), ([], 7))

    async def test_a_recognizer_that_fails_at_the_end_is_asked_again_and_keeps_the_room(self):
        for failures, asked in ((1, 2), (9, 2)):
            recognizer, answers = Recognizer(), iter([1] * failures)
            calls = []

            async def finish():
                calls.append(1)
                if next(answers, 0):
                    raise OSError("gone")
                return []

            recognizer.finish = finish
            with patch.object(workers, "RECOGNIZER_RETRY_SEC", 0.01):
                room, person, failed = self.room(recognizer)
                room.push_audio(person, tone(1, 1))
                await room.transcription_worker.close()
            self.assertEqual((failed, len(calls), recognizer.closed), ([], asked, True))

    async def test_a_recognizer_that_stays_broken_ends_the_room(self):
        recognizer = Recognizer()

        async def process(_):
            raise OSError("gone")

        recognizer.process = process
        with (
            patch.object(workers, "RECOGNIZER_RETRY_SEC", 0.01),
            patch.object(workers, "RECOGNIZER_GIVE_UP_SEC", 0.05),
        ):
            room, person, failed = self.room(recognizer)
            room.push_audio(person, tone(10, 1))
            await asyncio.sleep(0.2)
        self.assertEqual((failed, recognizer.closed), ([1], True))

    async def test_the_recognizer_hears_about_new_languages_once(self):
        recognizer, told = Recognizer(), []
        recognizer.set_languages = told.append
        room, person, _ = self.room(recognizer)
        room.push_audio(person, tone(1, 1))
        await asyncio.sleep(0.05)
        room.change_languages(person, "fr", None, None)
        room.push_audio(person, tone(1, 1))
        await room.transcription_worker.close()
        self.assertEqual(told, [room.speaks])
        self.assertIn("fr", told[0])


if __name__ == "__main__":
    unittest.main()
