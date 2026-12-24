import asyncio
import json
import unittest
from types import SimpleNamespace

from core.components.transcription.cohere.transcriber import HEADER, CohereTranscriber, count_already_said
from core.errors import ProcessError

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

    def test_words_already_said_are_found_even_when_the_end_is_heard_differently(self):
        self.assertEqual(count_already_said("we met at noon.".split(), "met at noon Then we".split()), 3)
        self.assertEqual(count_already_said("we met at noon.".split(), "we met at moon. Then".split()), 4)
        self.assertEqual(count_already_said(["Yes."], "Then we left".split()), 0)
