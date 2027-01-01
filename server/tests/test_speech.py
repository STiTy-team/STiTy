import asyncio
import base64
import threading
import unittest
from unittest.mock import patch

import numpy as np

from core.components.registry import Partial, Transcribed
from core.components.tts.client import TtsProcessError
from core.utils.audio import SAMPLING_RATE, MultiChannelAudio

from app.config import TtsSettings
from app.models.conversation import (
    Conversation,
    Inbox,
    Participant,
    SpeechFailed,
)
from app.models.audio import ConversationAudio
from app.services.conversation import workers
from app.services.metrics import WaterfallMetrics
from app.services.speech import RoomVoices, SpeechService
from app.services.speech import service as speech_module

LONG = "This is the first sentence of the reply. This is the second sentence of the reply. And this is the third one, which goes on for quite a bit longer than the others."


class FakeEngine:
    def __init__(self):
        self.alive = False
        self.starts = 0
        self.start_errors = 0
        self.calls = []
        self.observed = []
        self.cleared = []
        self.failing = set()
        self.dying = set()
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()

    def start(self):
        self.starts += 1
        if self.start_errors:
            self.start_errors -= 1
            raise TtsProcessError("no model")
        self.alive = True
        return {"ok": True}

    def synthesize(self, text, **options):
        self.calls.append((text, options))
        self.entered.set()
        self.gate.wait(5)
        if any(word in text for word in self.dying):
            self.alive = False
            raise TtsProcessError("died")
        if any(word in text for word in self.failing):
            return {"ok": False, "error": "bad text"}
        return {
            "ok": True,
            "sample_rate": options["sample_rate"],
            "matched": False,
            "pcm16_b64": base64.b64encode(text.encode()).decode(),
        }

    def observe_speaker(self, speaker_id, pcm):
        self.observed.append((speaker_id, len(pcm)))
        return {"ok": True}

    def clear_speakers(self, speaker_id):
        self.cleared.append(speaker_id)
        return {"ok": True}

    def close(self):
        self.gate.set()
        self.alive = False


async def until(condition, timeout=3.0):
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


async def receive(inbox, count):
    async with asyncio.timeout(3):
        return [await inbox.get() for _ in range(count)]


def said(chunk):
    return base64.b64decode(chunk.audio).decode()


class SpeechTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.metrics = WaterfallMetrics()
        patcher = patch.object(speech_module, "METRICS", self.metrics)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine = FakeEngine()

    async def open(self, **settings):
        service = SpeechService(
            TtsSettings(enabled=True, **settings),
            lambda _: self.engine,
            restart_delay_sec=0.01,
            watch_sec=0.02,
        )
        await service.start()
        self.addAsyncCleanup(service.close)
        return service

    def ask(self, service, who, inbox, number, text="Hello there.", language="en", **options):
        service.speak(who, inbox, utterance_id=str(number), text=text, language=language, **options)

    def count(self, name):
        for line in self.metrics.render_prometheus().splitlines():
            if line.startswith(f"{name} "):
                return int(line.split()[1])
        return 0


class SpeechServiceTests(SpeechTestCase):
    async def test_clauses_arrive_in_order_with_one_last(self):
        service, inbox = await self.open(), Inbox()
        self.ask(service, "a", inbox, 1, LONG, rate=9.0)
        self.ask(service, "a", inbox, 2)
        chunks = await receive(inbox, 4)
        self.assertEqual([c.utterance_id for c in chunks], ["1", "1", "1", "2"])
        self.assertEqual([c.seq for c in chunks], [0, 1, 2, 0])
        self.assertEqual([c.last for c in chunks], [False, False, True, True])
        self.assertEqual({c.sample_rate for c in chunks}, {24000})
        self.assertEqual(" ".join(said(c) for c in chunks[:3]), LONG)
        self.assertEqual("".join(c.text for c in chunks[:3]), LONG)
        self.assertEqual(self.engine.calls[0][1]["speed"], 1.5)
        self.assertEqual(self.count("stity_speech_synthesized_total"), 2)
        self.assertIn('count{stage="tts_first_chunk"} 2', self.metrics.render_prometheus())

    async def test_two_participants_take_turns(self):
        service, one, two = await self.open(), Inbox(), Inbox()
        self.engine.gate.clear()
        self.ask(service, "a", one, 1, LONG)
        await until(self.engine.entered.is_set)
        self.ask(service, "b", two, 1, "Short reply.")
        self.engine.gate.set()
        self.assertEqual(said((await receive(two, 1))[0]), "Short reply.")
        await receive(one, 3)
        self.assertEqual([t for t, _ in self.engine.calls].index("Short reply."), 1)

    async def test_stop_drops_queue_and_result_in_flight(self):
        service, inbox = await self.open(), Inbox()
        self.engine.gate.clear()
        self.ask(service, "a", inbox, 1, LONG)
        self.ask(service, "a", inbox, 2)
        await until(self.engine.entered.is_set)
        service.stop_speaking("a")
        self.ask(service, "a", inbox, 3, "After the stop.")
        self.engine.gate.set()
        chunk = (await receive(inbox, 1))[0]
        self.assertEqual((chunk.utterance_id, said(chunk)), ("3", "After the stop."))
        self.assertEqual(len(self.engine.calls), 2)
        self.assertEqual(self.count("stity_speech_dropped_total"), 2)

    async def test_stop_discards_chunks_not_yet_sent(self):
        service, inbox = await self.open(), Inbox()
        self.ask(service, "a", inbox, 1)
        await until(lambda: inbox.unsent_background == 1)
        service.stop_speaking("a")
        self.assertEqual(inbox.unsent_background, 0)

    async def test_failed_clause_fails_only_its_utterance(self):
        service, inbox = await self.open(), Inbox()
        self.engine.failing = {"second"}
        self.engine.gate.clear()
        self.ask(service, "a", inbox, 1, LONG)
        self.ask(service, "a", inbox, 2)
        self.engine.gate.set()
        await until(lambda: len(self.engine.calls) == 3)
        await until(lambda: inbox.unsent_background == 1)
        failed, chunk = await receive(inbox, 2)
        self.assertEqual(failed, SpeechFailed("1", "synthesis_failed"))
        self.assertEqual((chunk.utterance_id, chunk.last), ("2", True))
        self.assertEqual(self.count("stity_speech_failed_total"), 1)

    async def test_unexpected_engine_error_does_not_stop_the_service(self):
        service, inbox = await self.open(), Inbox()
        with patch.object(self.engine, "synthesize", side_effect=KeyError("x")):
            self.ask(service, "a", inbox, 1)
            self.assertEqual(await receive(inbox, 1), [SpeechFailed("1", "synthesis_failed")])
        self.ask(service, "a", inbox, 2)
        self.assertEqual((await receive(inbox, 1))[0].utterance_id, "2")

    async def test_refusals_name_their_reason(self):
        service, inbox = await self.open(max_queue=1), Inbox()
        self.engine.gate.clear()
        self.ask(service, "a", inbox, 1)
        self.ask(service, "a", inbox, 2)
        self.ask(service, "b", inbox, 3, "x" * 401)
        self.ask(service, "b", inbox, 4, "?!")
        self.ask(service, "b", inbox, 5, language="xx")
        failures = await receive(inbox, 4)
        self.assertEqual(
            [f.reason for f in failures],
            ["queue_full", "text_too_long", "empty_text", "unsupported_language"],
        )

    async def test_utterance_held_up_by_the_server_is_too_late(self):
        service, busy, inbox = await self.open(max_wait_ms=300), Inbox(), Inbox()
        self.engine.gate.clear()
        self.ask(service, "busy", busy, 1)
        await until(self.engine.entered.is_set)
        self.ask(service, "a", inbox, 1)
        await asyncio.sleep(0.4)
        self.engine.gate.set()
        self.assertEqual(await receive(busy, 1), [SpeechFailed("1", "too_late")])
        self.assertEqual(await receive(inbox, 1), [SpeechFailed("1", "too_late")])
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(self.count("stity_speech_dropped_total"), 2)

    async def test_waiting_behind_own_earlier_request_is_not_late(self):
        service, inbox = await self.open(max_wait_ms=300), Inbox()
        self.ask(service, "a", inbox, 1, LONG)
        await until(lambda: inbox.unsent_background == 2)
        self.ask(service, "a", inbox, 2)
        await asyncio.sleep(0.4)
        self.assertEqual(
            [(c.utterance_id, c.seq) for c in await receive(inbox, 4)],
            [("1", 0), ("1", 1), ("1", 2), ("2", 0)],
        )
        self.ask(service, "a", inbox, 3)
        self.ask(service, "a", inbox, 4)
        await until(lambda: inbox.unsent_background == 2)
        self.ask(service, "a", inbox, 5)
        await asyncio.sleep(0.4)
        self.assertEqual([c.utterance_id for c in await receive(inbox, 3)], ["3", "4", "5"])

    async def test_slow_phone_holds_back_its_own_synthesis_only(self):
        service, slow, fast = await self.open(max_wait_ms=0), Inbox(), Inbox()
        for number in range(5):
            self.ask(service, "slow", slow, number)
        await until(lambda: slow.unsent_background == 2)
        self.ask(service, "fast", fast, 1)
        await receive(fast, 1)
        await asyncio.sleep(0.05)
        self.assertEqual((slow.unsent_background, len(self.engine.calls)), (2, 3))
        self.assertEqual([c.utterance_id for c in await receive(slow, 5)], list("01234"))

    async def test_text_overtakes_waiting_speech(self):
        inbox = Inbox(size=1)
        inbox.put_background("speech 1")
        inbox.put_background("speech 2")
        inbox.put("text")
        self.assertEqual(await receive(inbox, 3), ["text", "speech 1", "speech 2"])

    async def test_process_death_fails_requests_then_recovers(self):
        service, inbox = await self.open(), Inbox()
        self.engine.dying = {"Boom"}
        self.engine.gate.clear()
        self.ask(service, "a", inbox, 1, "Boom goes it.")
        self.ask(service, "a", inbox, 2)
        self.engine.start_errors = 2
        self.engine.gate.set()
        self.assertEqual(
            await receive(inbox, 2),
            [SpeechFailed("1", "engine_failed"), SpeechFailed("2", "engine_failed")],
        )
        self.assertFalse(service.ready)
        self.ask(service, "a", inbox, 3)
        self.assertEqual(await receive(inbox, 1), [SpeechFailed("3", "unavailable")])
        await until(lambda: service.ready)
        self.assertEqual(self.engine.starts, 4)
        self.ask(service, "a", inbox, 4)
        self.assertEqual((await receive(inbox, 1))[0].utterance_id, "4")

    async def test_process_that_dies_while_idle_is_restarted(self):
        service = await self.open()
        self.engine.alive = False
        self.assertFalse(service.ready)
        await until(lambda: service.ready)
        self.assertEqual(self.engine.starts, 2)

    async def test_restart_waits_longer_while_the_process_keeps_dying(self):
        service, inbox = await self.open(), Inbox()
        self.engine.dying = {"Boom"}
        delays = []
        real_sleep = asyncio.sleep

        async def sleep(delay, *args):
            delays.append(delay)
            await real_sleep(0)

        with patch.object(speech_module.asyncio, "sleep", sleep):
            for number in range(3):
                self.ask(service, "a", inbox, number, "Boom goes it.")
                await receive(inbox, 1)
                async with asyncio.timeout(3):
                    while not service.ready:
                        await real_sleep(0.005)
        self.assertEqual([d for d in delays if d], [0.01, 0.02, 0.04])

    async def test_prewarm_cache_serves_speak_without_resynthesizing(self):
        service, inbox = await self.open(), Inbox()
        service.prewarm(text="Hello there.", language="en", rate=1.15, voice="room|S1")
        await until(lambda: len(self.engine.calls) == 1)
        await asyncio.sleep(0.05)
        self.ask(service, "a", inbox, 1, "Hello there.", language="en", rate=1.15, voice="room|S1")
        chunks = await receive(inbox, 1)
        self.assertEqual(chunks[0].utterance_id, "1")
        self.assertEqual(len(self.engine.calls), 1)

    async def test_failed_start_leaves_speech_off(self):
        self.engine.start_errors = 1
        service, inbox = await self.open(), Inbox()
        self.assertFalse(service.ready)
        self.ask(service, "a", inbox, 1)
        self.assertEqual(await receive(inbox, 1), [SpeechFailed("1", "unavailable")])
        self.assertEqual(service.stats(), {"speech_ready": 0, "speech_queue": 0})

    async def test_disabled_service_never_builds_an_engine(self):
        service = SpeechService(TtsSettings(), lambda _: self.fail("built an engine"))
        await service.start()
        self.assertFalse(service.ready)
        self.assertEqual(service.stats(), {})
        await service.close()


class RecordingProcessor:
    def __init__(self, records):
        self.records = records

    def start(self, **_):
        pass

    async def process(self, chunk):
        return self.records.get(round(chunk.start, 1), [])

    async def finish(self):
        return []

    async def close(self):
        pass


def line(speaker):
    return Transcribed("hello", "en", "dot", 0.0, 0.0, speaker=speaker)


class RoomVoiceTests(SpeechTestCase):
    async def hear_room(self, service, records, seconds=4.0):
        room = Conversation("ROOM")
        participant = Participant(id="p", inbox=Inbox(), lang="en")
        room.add(participant)
        room.audio = ConversationAudio()
        room.voices = RoomVoices(service)
        room.open_channel(participant)
        worker = workers.TranscriptionWorker(
            room, RecordingProcessor(records), on_fail=lambda: self.fail("room failed"), voices=room.voices
        )
        room.push_audio(participant, np.ones(int(seconds * SAMPLING_RATE), dtype=np.int16).tobytes())
        await worker.close()
        return room, participant

    async def test_line_audio_teaches_the_speaker_in_that_room_only(self):
        service = await self.open(match_speaker=True)
        records = {0.4: [Partial("hel", "en", 1)], 2.4: [line("Speaker 1")]}
        room, _ = await self.hear_room(service, records)
        other, _ = await self.hear_room(service, records)
        await until(lambda: len(self.engine.observed) == 2)
        key = room.voices.key("Speaker 1")
        self.assertNotEqual(key, other.voices.key("Speaker 1"))
        self.assertEqual(self.engine.observed[0], (key, round(2.2 * SAMPLING_RATE) * 2))
        self.assertEqual(room.voices.key("Speaker 9"), "")
        room.voices.close()
        await until(lambda: self.engine.cleared == [key])
        self.assertEqual(room.voices.key("Speaker 1"), "")
        self.assertNotEqual(other.voices.key("Speaker 1"), "")

    async def test_a_new_speaker_is_learned_before_their_first_line_ends(self):
        service = await self.open(match_speaker=True)
        records = {
            0.4: [Partial("so", "en", 1, speaker="Speaker 1")],
            1.0: [Partial("so if", "en", 2, speaker="Speaker 1")],
            1.8: [Partial("so if you", "en", 3, speaker="Speaker 1")],
            2.4: [Partial("so if you go", "en", 4, speaker="Speaker 1")],
        }
        room, _ = await self.hear_room(service, records)
        await until(lambda: self.engine.observed)
        await asyncio.sleep(0.05)
        self.assertEqual([key for key, _ in self.engine.observed], [room.voices.key("Speaker 1")])
        self.assertGreaterEqual(self.engine.observed[0][1], SAMPLING_RATE * 2)

    async def test_an_open_line_teaches_nothing_about_a_known_or_unknown_speaker(self):
        service = await self.open(match_speaker=True)
        records = {
            0.2: [Partial("a", "en", 1)],
            1.6: [line("Speaker 1")],
            1.8: [Partial("b", "en", 2, speaker="Speaker 1")],
            3.2: [Partial("b c", "en", 3, speaker="Speaker 1")],
            3.6: [Partial("b c d", "en", 4)],
        }
        await self.hear_room(service, records)
        await until(lambda: self.engine.observed)
        await asyncio.sleep(0.05)
        self.assertEqual(len(self.engine.observed), 1)

    async def test_mixed_short_and_unlabelled_lines_teach_nothing(self):
        service = await self.open(match_speaker=True)
        records = {
            0.2: [Partial("a", "en", 1)],
            0.6: [line("Speaker 1")],
            0.8: [Partial("b", "en", 2)],
            2.4: [line("Speaker 1"), line("Speaker 2")],
            2.6: [Partial("c", "en", 3)],
            3.8: [line("")],
        }
        await self.hear_room(service, records)
        await asyncio.sleep(0.05)
        self.assertEqual(self.engine.observed, [])

    async def test_broken_voice_matching_never_stops_transcription(self):
        service = await self.open(match_speaker=True)
        with patch.object(service, "observe", side_effect=RuntimeError("broken")):
            room, participant = await self.hear_room(
                service, {0.2: [Partial("a", "en", 1)], 2.0: [line("Speaker 1")], 3.0: [line("Speaker 1")]}
            )
        finals = [i for i in participant.inbox._items if isinstance(getattr(i, "record", None), Transcribed)]
        self.assertEqual(len(finals), 2)

    async def test_audio_kept_is_bounded(self):
        voices = RoomVoices(await self.open(match_speaker=True))
        for index in range(300):
            voices.hear(MultiChannelAudio(("a",), np.zeros((1, 3200), np.float32), index * 0.2))
        self.assertLessEqual(len(voices._recent), 62)



class EngineSettingsTests(unittest.TestCase):
    def test_the_voice_process_may_use_every_core_unless_told_otherwise(self):
        for slow_cores_only in (False, True):
            settings = TtsSettings(slow_cores_only=slow_cores_only)
            engine = speech_module.subprocess_engine(settings)
            self.assertEqual("--no-pin" not in engine._worker_command(), slow_cores_only)


if __name__ == "__main__":
    unittest.main()
