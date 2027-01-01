import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core.components.translation import usage
from core.components.translation.api import ApiTranslation

REPLY = {
    "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 2, "cost": 0.001},
}


class UsageOnAFullDiskTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "usage.jsonl"
        self.disk_is_full, self.log_works = False, True
        self.logged, self.asked = [], 0
        write = usage.os.write

        def maybe_full(file, data):
            if self.disk_is_full:
                raise OSError(28, "No space left on device")
            return write(file, data)

        def tell(log, level, message, *args):
            if self.log_works:
                self.logged.append(message % args)
            return self.log_works

        for target, name, new in ((usage.os, "write", maybe_full), (usage.logging, "tell", tell)):
            patcher = patch.object(target, name, new)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.translator = self.make_translator()

    def make_translator(self):
        async def post(url, json):
            self.asked += 1
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: REPLY)

        tr = ApiTranslation({"keep_trying_sec": 0}, cfg=None)
        tr.model = tr.fallback_model = "m"
        tr.url, tr.extra_body, tr.max_tokens, tr.reasoning_effort = "", {}, 8, ""
        tr.context_turns, tr.strip_punctuation = 0, False
        tr.usage_path, tr.calls, tr.failed, tr.cost_usd = self.path, 0, 0, 0.0
        tr.client = SimpleNamespace(post=post)
        return tr

    def translate(self):
        return asyncio.run(self.translator.translate("안녕", "en", "ko"))[0]

    def saved(self):
        return [json.loads(line)["cost"] for line in self.path.read_text().splitlines()]

    @property
    def book(self):
        return usage.book(self.path)

    def test_the_translation_is_kept_and_the_log_has_the_cost(self):
        self.disk_is_full = True
        self.assertEqual([self.translate(), self.translate()], ["hello", "hello"])
        costs = [json.loads(line.removeprefix("[USAGE-CALL] "))["cost"] for line in self.logged]
        self.assertEqual(costs, [0.001, 0.001])
        self.assertEqual((self.book.unsaved, self.book.failures, self.book.blocked), (2, 2, False))

    def test_the_file_gets_the_missing_calls_once_it_can_be_written(self):
        self.translate()
        self.disk_is_full = True
        self.translate()
        self.translate()
        self.disk_is_full = False
        self.translate()
        self.assertEqual(self.saved(), [0.001] * 4)
        self.assertEqual(self.book.unsaved, 0)

    def test_paid_calls_stop_only_when_neither_disk_nor_log_works(self):
        self.disk_is_full, self.log_works = True, False
        self.assertEqual(self.translate(), "hello")
        self.assertTrue(self.book.blocked)
        self.assertEqual(self.translate(), "")
        self.assertEqual(self.asked, 1)

        self.log_works = True
        self.assertEqual(self.translate(), "hello")
        self.assertEqual((self.asked, len(self.logged)), (2, 2))
        self.assertFalse(self.book.blocked)

    def test_a_disk_that_works_again_also_unblocks(self):
        self.disk_is_full, self.log_works = True, False
        self.translate()
        self.disk_is_full = False
        self.assertEqual(self.translate(), "hello")
        self.assertEqual(self.saved(), [0.001, 0.001])

    def test_half_a_line_does_not_stay_in_the_file(self):
        self.translate()
        real = usage.os.write
        with patch.object(usage.os, "write", lambda file, data: real(file, data[:10])):
            self.translate()
        self.assertEqual(self.saved(), [0.001])
        self.translate()
        self.assertEqual(self.saved(), [0.001] * 3)

    def test_leaving_early_does_not_cut_a_paid_call_off(self):
        async def run():
            answer = asyncio.Event()
            post = self.translator.client.post

            async def slow_post(url, json):
                await answer.wait()
                return await post(url, json)

            self.translator.client.post = slow_post
            self.translator.client.aclose = lambda: asyncio.sleep(0)
            line = asyncio.create_task(self.translator.translate("안녕", "en", "ko"))
            await asyncio.sleep(0.01)
            line.cancel()
            await asyncio.wait({line})
            answer.set()
            await self.translator.close()

        asyncio.run(run())
        self.assertEqual(self.saved(), [0.001])

    def test_a_draft_nobody_waits_for_is_still_paid_for_but_no_longer_heard(self):
        arrived, left, heard = asyncio.Event(), asyncio.Event(), []
        local_asked = []

        class Reply:
            def raise_for_status(self):
                pass

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"Half"}}]}'
                arrived.set()
                await left.wait()
                yield 'data: {"choices":[{"delta":{"content":" a line."}}]}'
                yield f'data: {json.dumps({"usage": REPLY["usage"], "choices": [{"delta": {}, "finish_reason": "stop"}]})}'

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

        async def local(*_, **__):
            local_asked.append(1)
            return "local", "ko"

        tr = self.translator
        tr.stream_drafts, tr._fallback_cfg, tr._breaker_failures = True, {"model": "m"}, 1
        tr._translate_local = local
        tr.client = SimpleNamespace(stream=lambda *_, **__: Reply(), aclose=lambda: asyncio.sleep(0))

        async def run():
            draft = asyncio.create_task(tr.translate("안녕", "en", "ko", on_delta=heard.append))
            await arrived.wait()
            draft.cancel()
            await asyncio.wait({draft})
            self.assertTrue(draft.cancelled())
            left.set()
            await tr.close()
            self.assertEqual(len(tr._requests), 0)

        asyncio.run(run())
        self.assertEqual((heard, self.saved()), (["Half"], [0.001]))
        self.assertEqual((local_asked, tr.failed, tr.degraded, tr._consecutive_failures), ([], 0, False, 0))


if __name__ == "__main__":
    unittest.main()
