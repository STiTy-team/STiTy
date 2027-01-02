import asyncio
import time
import unittest
from unittest.mock import patch

from core.components.registry import Partial, Transcribed, Translated
from core.pipeline.base import Processor

from app.models.conversation import Conversation, Inbox, Participant
from app.models.conversation import conversation as rooms
from app.services.conversation import workers
from app.services.metrics import WaterfallMetrics


def said(text):
    return Transcribed(text, "ko", "dot", 1.0, 0.0)


class Translator(Processor):
    """Answers at once, hangs while `open` is cleared, and fails on lines in `broken`."""

    parts: dict = {}

    def __init__(self):
        self.open = asyncio.Event()
        self.open.set()
        self.broken = lambda text: False
        self.starts, self.asked, self.skipped, self.closed = 0, [], [], False

    def start(self, **_):
        self.starts += 1

    def accepts(self, record):
        return isinstance(record, Transcribed)

    async def process(self, record):
        self.asked.append(record.original)
        await self.open.wait()
        if self.broken(record.original):
            raise RuntimeError("broken")
        return [Translated(record.original, record.original.upper(), "ko", "en", "dot", 1.0, 0.0)]

    def skip(self, record):
        self.skipped.append(record.original)

    def forget_line(self):
        pass

    async def close(self):
        self.closed = True


class OutageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.metrics = WaterfallMetrics()
        for name, value in (
            ("METRICS", self.metrics),
            ("TRANSLATION_LATE_SEC", 0.05),
            ("TRANSLATION_CLOSE_SEC", 0.1),
            ("MAX_WAITING_LINES", 4),
        ):
            patcher = patch.object(workers, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(rooms, "SETTLE_SEC", 0.1)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.room = Conversation("ROOM")
        self.new_app = self.person("new", takes_late_translations=True)
        self.old_app = self.person("old")
        self.translator = Translator()
        self.worker = workers.TranslationWorker(self.room, "en", self.translator)
        self.room.translation_workers["en"] = self.worker
        self.addAsyncCleanup(self.stop)

    async def stop(self):
        self.translator.open.set()
        await self.worker.close()

    def person(self, name, **options):
        person = Participant(id=name, inbox=Inbox(), lang="ko", target_lang="en", **options)
        self.room.add(person)
        return person

    def say(self, *lines):
        for line in lines:
            self.room.publish(self.room.stamp(said(line), 0.0, 1.0))

    def shown(self, person):
        out = []
        while person.inbox._items:
            for event in person.delivery.accept(person.inbox._items.popleft()):
                if hasattr(event, "original"):
                    out.append((event.original, event.translation) + (("...",) if event.pending else ()))
        return out

    async def test_a_quick_translation_arrives_as_before(self):
        self.say("a", "b")
        await self.worker.settle()
        for person in (self.new_app, self.old_app):
            self.assertEqual(self.shown(person), [("a", "A"), ("b", "B")])
        await asyncio.sleep(0.1)
        self.assertEqual(self.shown(self.new_app), [])
        self.assertNotIn("translations_late", self.metrics.render_prometheus())

    async def test_a_late_line_is_shown_as_said_and_filled_in_afterwards(self):
        self.translator.open.clear()
        self.say("a", "b")
        await asyncio.sleep(0.08)
        self.assertEqual(self.shown(self.new_app), [("a", "", "..."), ("b", "", "...")])
        self.assertEqual(self.shown(self.old_app), [])
        self.assertEqual(self.worker.state, workers.WorkerState.BEHIND)

        self.translator.open.set()
        self.say("c")
        await self.worker.settle()
        self.assertEqual(self.shown(self.new_app), [("a", "A"), ("b", "B"), ("c", "C")])
        self.assertEqual(self.shown(self.old_app), [("a", "A"), ("b", "B"), ("c", "C")])
        self.assertEqual(self.worker.state, workers.WorkerState.OK)

    async def test_a_line_said_before_its_language_goes_elsewhere_never_blocks_later_ones(self):
        for person in (self.new_app, self.old_app):
            person.set_languages("ko", "en", {"ko": ["en"], "ja": ["en"]})
        self.translator.open.clear()
        self.say("a", "b")
        await asyncio.sleep(0)
        for person in (self.new_app, self.old_app):
            self.room.change_languages(person, None, None, {"ko": ["fr"], "ja": ["en"]})
        self.translator.open.set()
        self.room.publish(self.room.stamp(Transcribed("c", "ja", "dot", 1.0, 0.0), 0.0, 1.0))
        await self.worker.settle()
        for person in (self.new_app, self.old_app):
            self.assertEqual(self.shown(person), [("a", "A"), ("b", "B"), ("c", "C")])

    async def test_a_late_line_stops_waiting_when_its_language_is_dropped(self):
        self.translator.open.clear()
        self.say("a")
        await asyncio.sleep(0.08)
        self.assertEqual(self.shown(self.new_app), [("a", "", "...")])
        self.room.change_languages(self.new_app, None, "fr", None)
        self.translator.open.set()
        await self.worker.settle()
        self.assertEqual(self.shown(self.new_app), [("a", "")])

    async def test_too_many_lines_shed_the_oldest_and_translation_goes_on(self):
        self.translator.open.clear()
        self.say("a")
        await asyncio.sleep(0)
        self.say("b", "c", "d", "e", "f", "g")
        self.assertEqual(self.worker.lines_waiting, 5)
        self.translator.open.set()
        await self.worker.settle()
        self.say("h")
        await self.worker.settle()

        expected = [("a", "A"), ("b", ""), ("c", ""), *((x, x.upper()) for x in "defgh")]
        self.assertEqual(self.shown(self.new_app), expected)
        self.assertEqual(self.shown(self.old_app), expected)
        self.assertEqual(self.translator.asked, list("adefgh"))
        self.assertEqual(self.translator.skipped, ["b", "c"])
        self.assertIn("stity_translations_shed_total 2", self.metrics.render_prometheus())

    async def test_hundreds_of_drafts_and_lines_never_stop_the_worker(self):
        self.translator.open.clear()
        lines = []
        for i in range(400):
            partial = Partial(text=f"draft {i}", language="ko", seq=i)
            self.room.publish(self.room.stamp(partial, 0.0, 1.0))
            self.say(f"line {i}")
            lines += self.shown(self.old_app)
        self.translator.open.set()
        await self.worker.settle()
        self.say("after")
        await self.worker.settle()
        lines += self.shown(self.old_app)
        self.assertEqual(len(lines), 401)
        self.assertEqual(lines[-1], ("after", "AFTER"))

    async def test_a_failing_line_is_shown_and_the_next_one_translated(self):
        self.translator.broken = lambda text: text == "b"
        self.say("a", "b", "c")
        await self.worker.settle()
        self.assertEqual(self.shown(self.old_app), [("a", "A"), ("b", ""), ("c", "C")])
        self.assertEqual(self.translator.starts, 2)

    async def test_failing_again_and_again_pauses_and_then_tries_again(self):
        self.translator.broken = lambda text: True
        lines = [f"{i}" for i in range(8)]
        with patch.object(workers, "MAX_WAITING_LINES", 32):
            self.say(*lines)
            await self.worker.settle()
        self.assertEqual(self.shown(self.old_app), [(line, "") for line in lines])
        self.assertEqual(len(self.translator.asked), workers.MAX_FAILURES_IN_A_ROW)
        self.assertEqual(self.worker.state, workers.WorkerState.PAUSED)

        self.translator.broken = lambda text: False
        self.worker._paused_until = 0.0
        self.say("back")
        await self.worker.settle()
        self.assertEqual(self.shown(self.old_app), [("back", "BACK")])
        self.assertEqual(self.worker.state, workers.WorkerState.OK)

    async def test_end_waits_for_what_finishes_in_time(self):
        self.translator.open.clear()
        self.say("a")
        asyncio.get_running_loop().call_later(0.03, self.translator.open.set)
        await self.room.settle_translations()
        self.assertEqual(self.shown(self.old_app), [("a", "A")])

    async def test_end_during_a_hang_is_short_idle_and_shows_the_lines(self):
        self.translator.open.clear()
        self.say("a", "b")
        cpu, began = time.process_time(), time.monotonic()
        await self.room.settle_translations()
        self.assertEqual(self.room.remove(self.old_app), [None])
        self.assertLess(time.monotonic() - began, 0.3)
        self.assertLess(time.process_time() - cpu, 0.05)
        self.assertEqual(self.shown(self.old_app), [("a", ""), ("b", "")])

    async def test_closing_during_a_hang_gives_up_and_still_cleans_up(self):
        self.translator.open.clear()
        self.say("a")
        began = time.monotonic()
        await workers.close_workers([self.worker, None])
        self.assertLess(time.monotonic() - began, 0.3)
        await workers.finish_within(1.0, [])
        self.assertTrue(self.translator.closed)
        self.assertFalse(workers._still_closing)

    async def test_a_shutdown_leaves_what_never_ends_behind(self):
        began = time.monotonic()
        await workers.finish_within(0.05, [asyncio.sleep(30)])
        self.assertLess(time.monotonic() - began, 0.3)

    async def test_real_api_402_triggers_worker_failure_metric_and_untranslated(self):
        import httpx
        from core.components.translation.api import ApiTranslation
        from core.pipeline.revising_processor import RevisingTranslationProcessor

        api = ApiTranslation({"model": "m"}, cfg=None)
        api.context_turns = 1
        api.strip_punctuation = False
        api.context_on_fragments = False
        api.spoken_register = False
        api.failed = 0

        async def fail_402(_messages, *, allow_empty=False):
            req = httpx.Request("POST", "http://x")
            raise httpx.HTTPStatusError("402", request=req, response=httpx.Response(402, request=req))

        api._ask = fail_402
        proc = RevisingTranslationProcessor({"translation": api})
        room = Conversation("ROOM402")
        person = Participant(id="p", inbox=Inbox(), lang="ko", target_lang="en")
        room.add(person)
        worker = workers.TranslationWorker(room, "en", proc)
        room.translation_workers["en"] = worker
        try:
            room.publish(room.stamp(Partial(text="오늘 회의는", language="ko", seq=1), 0.0, 0.5))
            await worker.settle()
            self.assertNotIn("stity_translation_failures_total", self.metrics.render_prometheus())

            room.publish(room.stamp(said("오늘 회의는 끝났어요."), 0.0, 1.0))
            await worker.settle()
            self.assertIn("stity_translation_failures_total 1", self.metrics.render_prometheus())
            self.assertEqual(self.shown(person), [("오늘 회의는 끝났어요.", "")])
        finally:
            await worker.close()


if __name__ == "__main__":
    unittest.main()
