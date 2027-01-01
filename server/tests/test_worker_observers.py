import asyncio
import unittest
from unittest.mock import patch

from core.components.registry import Partial, Transcribed, Translated
from core.pipeline.base import Processor

from app.models.conversation import Conversation, Inbox, Participant
from app.services.conversation import workers
from app.services.conversation.conversation import ConversationService
from app.services.conversation.errors import ConversationNotFound
from app.services.copilot import CopilotCollector
from app.services.metrics import WaterfallMetrics


class PiecewiseProcessor(Processor):
    def start(self, **_):
        pass

    def accepts(self, record):
        return isinstance(record, (Partial, Transcribed))

    def skip(self, record):
        pass

    async def process(self, record):
        if isinstance(record, Partial):
            return [Translated("", "I will send it", "ko", "en", "lcp", 0.0, 1.0)]
        return [Translated(record.original, "by November 3.", "ko", "en", "dot", 2.0, 2.1, speaker=record.speaker)]

    async def close(self):
        pass


class BrokenCollector:
    def observe(self, event, lang):
        raise RuntimeError("broken")


async def run_room(copilot):
    room = Conversation("ROOM", copilot=copilot)
    participant = Participant(id="p1", inbox=Inbox(), lang="ko", target_lang="en")
    room.add(participant)
    worker = workers.TranslationWorker(room, "en", PiecewiseProcessor({}), copilot=copilot)
    for record in (
        Partial("11월 3일까지", "ko", 1),
        Transcribed("11월 3일까지 보내드릴게요.", "ko", "dot", 2.0, 2.1, speaker="Speaker 1"),
        Transcribed("Sounds good.", "en", "dot", 3.0, 3.1, speaker="Speaker 2"),
    ):
        room.publish(room.stamp(record, 0.0, 2.0))
        await worker.settle()
    await worker.settle()
    await worker.close()
    return room, participant


class WorkerObserverTests(unittest.TestCase):
    def run_room(self, copilot):
        metrics = WaterfallMetrics()
        with patch.object(workers, "METRICS", metrics):
            room, participant = asyncio.run(run_room(copilot))
        return room, participant, metrics.render_prometheus()

    def test_notes_join_early_pieces_and_keep_untranslated_lines(self):
        room, _, _ = self.run_room(CopilotCollector())
        exported = room.copilot.notes("en").export_json()
        self.assertEqual(
            [(t["original"], t["translation"]) for t in exported["transcript"]],
            [("11월 3일까지 보내드릴게요.", "I will send it by November 3."), ("Sounds good.", "")],
        )
        self.assertEqual(exported["summary"]["action_items"][0]["speaker"], "S1")

    def test_worker_feeds_metrics(self):
        _, _, text = self.run_room(None)
        self.assertIn('stity_stage_latency_ms_count{stage="mt_final"} 1', text)
        self.assertIn("stity_spoken_early_total 1", text)

    def test_broken_notes_never_stop_translation(self):
        _, participant, _ = self.run_room(BrokenCollector())
        published = [i.record for i in participant.inbox._items if hasattr(i, "record")]
        self.assertIn("by November 3.", [r.translation for r in published if isinstance(r, Translated)])

    def test_notes_need_the_setting_and_a_place_in_the_room(self):
        service = ConversationService.__new__(ConversationService)
        participant = Participant(id="p1", inbox=Inbox())
        room = Conversation("ROOM", participants={"p1": participant}, copilot=CopilotCollector())
        service.conversations = {"ROOM": room}
        self.assertEqual(service.notes("ROOM", "p1", "en").summary()["turn_count"], 0)
        with self.assertRaises(ConversationNotFound):
            service.notes("ROOM", "stranger", "en")
        room.copilot = None
        with self.assertRaises(ConversationNotFound):
            service.notes("ROOM", "p1", "en")


if __name__ == "__main__":
    unittest.main()
