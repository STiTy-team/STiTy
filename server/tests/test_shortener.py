import asyncio
import unittest
from types import SimpleNamespace

from app.models.conversation import Inbox, LineShortened
from app.services.speech.shortener import LineShortener, spoken_form


class FakeForm:
    def __init__(self, error=None):
        self.error = error
        self.asked = []
        self.gate = asyncio.Event()
        self.gate.set()
        self.closed = False

    async def load(self):
        if self.error:
            raise self.error

    async def shorten(self, line, language):
        self.asked.append((line, language))
        await self.gate.wait()
        if "boom" in line:
            raise RuntimeError("boom")
        return None if "keep" in line else line[:4]

    async def close(self):
        self.closed = True


class LineShortenerTests(unittest.IsolatedAsyncioTestCase):
    async def open(self, form):
        shortener = LineShortener(form)
        await shortener.start()
        self.addAsyncCleanup(shortener.close)
        return shortener

    def ask(self, shortener, inbox, number, text="long enough", who="a"):
        shortener.ask(who, inbox, line_id=str(number), text=text, language="ko-KR")

    async def settle(self):
        for _ in range(5):
            await asyncio.sleep(0)

    async def test_answers_only_with_a_shorter_line(self):
        form, inbox = FakeForm(), Inbox()
        shortener = await self.open(form)
        for number, text in enumerate(("long enough", "keep this", "boom")):
            self.ask(shortener, inbox, number, text)
        await self.settle()
        self.assertEqual(len(inbox), 1)
        self.assertEqual(await inbox.get(), LineShortened("0", "long"))
        self.assertEqual(form.asked[0], ("long enough", "ko"))

    async def test_one_listener_cannot_take_every_slot(self):
        form, inbox = FakeForm(), Inbox()
        form.gate.clear()
        shortener = await self.open(form)
        for number in range(9):
            self.ask(shortener, inbox, number)
        self.ask(shortener, inbox, 9, who="b")
        await self.settle()
        self.assertEqual(len(form.asked), 5)
        form.gate.set()
        await self.settle()
        self.ask(shortener, inbox, 10)
        await self.settle()
        self.assertEqual(len(form.asked), 6)

    async def test_off_or_broken_means_silence(self):
        for form in (None, FakeForm(RuntimeError("no key"))):
            shortener, inbox = await self.open(form), Inbox()
            self.assertFalse(shortener.ready)
            self.ask(shortener, inbox, 1)
            await self.settle()
            self.assertEqual(len(inbox), 0)

    async def test_closing_drops_what_is_still_asked(self):
        form, inbox = FakeForm(), Inbox()
        form.gate.clear()
        shortener = await self.open(form)
        self.ask(shortener, inbox, 1)
        await self.settle()
        await shortener.close()
        self.assertTrue(form.closed)
        self.assertEqual(len(inbox), 0)

    def test_needs_the_setting_and_a_cloud_translator(self):
        def config(on, translation):
            options = {"translation": translation}
            return SimpleNamespace(
                tts=SimpleNamespace(shorten_waiting_lines=on),
                stity=SimpleNamespace(pipeline=SimpleNamespace(options=options)),
            )

        cloud = {"name": "api", "model": "m"}
        self.assertIsNotNone(spoken_form(config(True, cloud)))
        self.assertIsNone(spoken_form(config(False, cloud)))
        self.assertIsNone(spoken_form(config(True, {"name": "local", "model": "m"})))
        self.assertIsNone(spoken_form(config(True, None)))


if __name__ == "__main__":
    unittest.main()
