import asyncio
import json
import socket
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.components.transcription.cohere import transcriber
from core.components.transcription.cohere.transcriber import HEADER, CohereTranscriber, count_already_said
from core.errors import ProcessError


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


SECOND = b"\x00" * 32000


class FakeWorker:
    """Hears one more word per second of audio and drops the connection when told to."""

    def __init__(self, words, drops):
        self.words, self.drops, self.starts = words, list(drops), 0

    async def session(self, reader, writer):
        def reply(**fields):
            writer.write(json.dumps(fields).encode() + b"\n")

        reply(model="m", device="cpu", quant="none")
        first = heard = 0
        try:
            while True:
                op, size = HEADER.unpack(await reader.readexactly(HEADER.size))
                audio = await reader.readexactly(size)
                if op == b"S":
                    self.starts += 1
                    reply(final="", pending="", language="en")
                    continue
                if op == b"A":
                    if self.drops and self.clock >= self.drops[0]:
                        self.drops.pop(0)
                        break
                    if heard == first == 0:
                        first = heard = self.clock - len(audio) // 32000
                new = self.words[heard : self.clock]
                heard = self.clock
                reply(final=" " + " ".join(new) if new else "", pending="", language="en")
        except asyncio.IncompleteReadError:
            pass
        writer.close()


class RecoveryTest(unittest.TestCase):
    def lines(self, drops):
        words = "We met at noon. Then we had some noodles. It was really good.".split()

        async def run():
            worker = FakeWorker(words, drops)
            server = await asyncio.start_server(worker.session, "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            cfg = SimpleNamespace(stity=SimpleNamespace(commit=SimpleNamespace(enable_dot_commit=True)))
            t = CohereTranscriber(CohereTranscriber.validate({"model": "m", "port": port}), cfg=cfg)
            await t.load()
            t.start(languages=["en"])
            out = []
            for worker.clock in range(1, len(words) + 1):
                out += await t.transcribe(SECOND)
            out += await t.finish()
            await t.close()
            server.close()
            return [x.original for x in out if x.type == "transcribed"], worker.starts

        return asyncio.run(run())

    whole = ["We met at noon.", "Then we had some noodles.", "It was really good."]

    def test_nothing_is_lost_or_repeated_when_the_worker_drops(self):
        self.assertEqual(self.lines([]), (self.whole, 1))
        for at in (1, 3, 5, 7, 11):
            self.assertEqual(self.lines([at]), (self.whole, 2), at)

    def test_a_worker_that_fails_again_at_once_ends_the_stream(self):
        with self.assertRaises((ProcessError, OSError)):
            self.lines([3, 3, 3])

    def test_a_worker_that_comes_back_later_is_found_again(self):
        async def run():
            words = self.whole[0].split()
            worker = FakeWorker(words, [2, 2, 3, 3])
            server = await asyncio.start_server(worker.session, "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            cfg = SimpleNamespace(stity=SimpleNamespace(commit=SimpleNamespace(enable_dot_commit=True)))
            t = CohereTranscriber(CohereTranscriber.validate({"model": "m", "port": port}), cfg=cfg)
            await t.load()
            t.start(languages=["en"])
            out, failures = [], 0
            for worker.clock in range(1, len(words) + 1):
                try:
                    out += await t.transcribe(SECOND)
                except (ProcessError, OSError):
                    failures += 1
            out += await t.finish()
            await t.close()
            server.close()
            return [x.original for x in out if x.type == "transcribed"], failures

        self.assertEqual(asyncio.run(run()), (self.whole[:1], 3))

    def test_an_echo_check_answered_too_late_does_not_shift_every_later_answer(self):
        async def session(reader, writer):
            def reply(**fields):
                writer.write(json.dumps(fields).encode() + b"\n")

            reply(model="m", device="cpu", quant="none")
            new = True
            try:
                while True:
                    op, size = HEADER.unpack(await reader.readexactly(HEADER.size))
                    await reader.readexactly(size)
                    if op == b"E":
                        await asyncio.sleep(0.1)
                        reply(text="echo")
                    elif op == b"F":
                        reply(final=" and left.", pending="", language="en")
                    else:
                        final = " We met" if op == b"A" and new else ""
                        new = new and op != b"A"
                        reply(final=final, pending="", language="en")
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
            writer.close()

        async def run():
            server = await asyncio.start_server(session, "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            cfg = SimpleNamespace(stity=SimpleNamespace(commit=SimpleNamespace(enable_dot_commit=True)))
            t = CohereTranscriber(CohereTranscriber.validate({"model": "m", "port": port}), cfg=cfg)
            await t.load()
            t.start(languages=["en"])
            await t.transcribe(SECOND)
            sound = np.ones(16000, dtype=np.float32)
            with patch.object(transcriber, "REPLY_TIMEOUT_SEC", 0.05):
                self.assertIsNone(await t.recover_echo_bargein(sound, [sound], "hello"))
            await asyncio.sleep(0.1)
            await t.transcribe(SECOND)
            out = await t.finish()
            await t.close()
            server.close()
            return [x.original for x in out if x.type == "transcribed"]

        self.assertEqual(asyncio.run(run()), ["We met and left."])

    def test_words_already_said_are_found_even_when_the_end_is_heard_differently(self):
        self.assertEqual(count_already_said("we met at noon.".split(), "met at noon Then we".split()), 3)
        self.assertEqual(count_already_said("we met at noon.".split(), "we met at moon. Then".split()), 4)
        self.assertEqual(count_already_said(["Yes."], "Then we left".split()), 0)


class SharedStartTest(unittest.TestCase):
    def test_rooms_that_lost_the_worker_together_start_one(self):
        async def run():
            starts, up = [], asyncio.Event()

            async def start():
                starts.append(1)
                await up.wait()

            rooms = [CohereTranscriber(CohereTranscriber.validate({"port": 1}), cfg=None) for _ in range(4)]
            for room in rooms:
                room._start_worker_unless_running = start
            waiting = [asyncio.create_task(room._start_shared_worker()) for room in rooms]
            await asyncio.sleep(0)
            waiting[0].cancel()
            up.set()
            results = await asyncio.gather(*waiting, return_exceptions=True)
            first = len(starts)
            await rooms[0]._start_shared_worker()
            return [type(r).__name__ for r in results], first, len(starts)

        self.assertEqual(asyncio.run(run()), (["CancelledError"] + ["NoneType"] * 3, 1, 2))

    def test_a_failed_start_reaches_every_room_and_can_be_tried_again(self):
        async def run():
            async def start():
                raise ProcessError("no memory")

            rooms = [CohereTranscriber(CohereTranscriber.validate({"port": 2}), cfg=None) for _ in range(2)]
            for room in rooms:
                room._start_worker_unless_running = start
            failed = await asyncio.gather(*(r._start_shared_worker() for r in rooms), return_exceptions=True)
            rooms[0]._start_worker_unless_running = lambda: asyncio.sleep(0)
            await rooms[0]._start_shared_worker()
            return [str(e) for e in failed]

        self.assertEqual(asyncio.run(run()), ["no memory"] * 2)

    def test_a_new_room_brings_a_dead_worker_back(self):
        async def run():
            port = free_port()
            settings = CohereTranscriber.validate({"model": "m", "port": port})
            servers = []

            async def start():
                worker = FakeWorker([], [])
                servers.append(await asyncio.start_server(worker.session, "127.0.0.1", port))

            for expected in (1, 2):
                room = CohereTranscriber(settings, cfg=None)
                room._start_worker_unless_running = start
                await room.load()
                self.assertEqual(len(servers), expected)
                await room.close()
                servers[-1].close()

        asyncio.run(run())


class RehearTest(unittest.TestCase):
    def lines(self, first, again, said=(), met=()):
        async def run():
            settings = {"model": "m", "detect_language": True, "open_languages": True, "rehear_confidence": -0.25}
            cfg = SimpleNamespace(stity=SimpleNamespace(commit=SimpleNamespace(enable_dot_commit=True)))
            t = CohereTranscriber(CohereTranscriber.validate(settings), cfg=cfg)
            t.start(languages=["ko", "en"])
            t.said, asked = list(said), []
            t.met_languages |= set(met)

            async def send(op, payload):
                if op == b"S":
                    asked.append(json.loads(payload)["languages"])
                text, language, score = first if len(asked) == 1 else again
                words = text.split() if op in (b"F", b"W") else []
                return {"final": " ".join(words), "pending": "", "language": language, "scores": [[score, 1]] * len(words)}

            t._send = send
            await t.transcribe(SECOND)
            out = [(x.original, x.language) for x in await t.finish("vad") if x.type == "transcribed"]
            return out, len(asked), asked[-1]

        return asyncio.run(run())

    def test_one_word_in_an_unmet_language_is_heard_again_in_the_conversations_own(self):
        self.assertEqual(self.lines(("うん。", "ja", -0.1), ("응.", "ko", -0.1)), ([("응.", "ko")], 2, ["ko", "en"]))

    def test_an_unsure_second_hearing_changes_nothing(self):
        self.assertEqual(self.lines(("うん。", "ja", -0.1), ("응.", "ko", -0.6))[0], [("うん。", "ja")])

    def test_words_of_the_line_before_are_not_said_twice(self):
        self.assertEqual(self.lines(("うん。", "ja", -0.1), ("갔어요. 응.", "ko", -0.1), ["어제", "갔어요."])[0], [("응.", "ko")])

    def test_a_clear_line_or_an_own_language_is_not_heard_again(self):
        self.assertEqual(self.lines(("Où est la gare ?", "fr", -0.1), ("x", "en", 0.0))[1], 1)
        self.assertEqual(self.lines(("응.", "ko", -0.9), ("x", "en", 0.0))[1], 1)

    def test_an_unsure_line_is_heard_again_even_when_its_language_was_met(self):
        self.assertEqual(self.lines(("Merci beaucoup.", "fr", -0.6), ("맥주 볶음.", "ko", -0.1), met=["fr"])[0], [("맥주 볶음.", "ko")])
        self.assertEqual(self.lines(("Merci.", "fr", -0.1), ("x", "en", 0.0), met=["fr"])[1], 1)
