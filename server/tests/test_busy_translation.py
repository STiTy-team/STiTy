import asyncio
import unittest

from core.components.registry import Partial, Transcribed, Translated
from core.pipeline.base import Processor

from app.models.conversation import Conversation, Inbox, Participant
from app.services.conversation import workers


class SlowProcessor(Processor):
    parts: dict = {}

    def __init__(self):
        self.seen = []
        self.gate = asyncio.Event()

    def start(self, **_):
        pass

    def accepts(self, item):
        return True

    async def process(self, item):
        self.seen.append(item.text if isinstance(item, Partial) else item.original)
        await self.gate.wait()
        if isinstance(item, Transcribed):
            return [Translated(item.original, "translated", item.language, "en", item.commit_reason, 1.0, 0.0)]
        return []

    async def close(self):
        pass


def partial(text, seq):
    return Partial(text=text, language="ko", seq=seq)


def final(text):
    return Transcribed(text, "ko", "dot", 1.0, 0.0)


class BusyTranslationTests(unittest.IsolatedAsyncioTestCase):
    async def play(self, *records, together=True):
        room = Conversation("ROOM")
        room.add(Participant(id="p", inbox=Inbox(), lang="ko", target_lang="en"))
        processor = SlowProcessor()
        worker = workers.TranslationWorker(room, "en", processor)
        if not together:
            processor.gate.set()
        for at, record in enumerate(records):
            room.publish(room.stamp(record, float(at), at + 1.0))
            if not together or at == 0:
                for _ in range(20):
                    await asyncio.sleep(0)
        processor.gate.set()
        await worker.settle()
        await worker.close()
        return processor.seen

    async def test_outdated_drafts_are_skipped_while_behind(self):
        seen = await self.play(partial("a", 1), partial("a b", 2), partial("a b c", 3), partial("a b c d", 4))
        self.assertEqual(seen, ["a", "a b c d"])

    async def test_every_final_and_the_last_draft_of_an_open_line_are_kept(self):
        seen = await self.play(
            partial("a", 1), partial("a b", 2), final("a b c."), partial("d", 3), partial("d e", 4), final("d e f."), partial("g", 5)
        )
        self.assertEqual(seen, ["a", "a b c.", "d e f.", "g"])

    async def test_the_clearing_partial_is_never_skipped(self):
        seen = await self.play(partial("a", 1), partial("a b", 2), partial("", 3), partial("c", 4), partial("c d", 5))
        self.assertEqual(seen, ["a", "", "c d"])

    async def test_every_draft_is_translated_when_not_behind(self):
        records = (partial("a", 1), partial("a b", 2), final("a b c."), partial("d", 3))
        self.assertEqual(await self.play(*records, together=False), ["a", "a b", "a b c.", "d"])


if __name__ == "__main__":
    unittest.main()
