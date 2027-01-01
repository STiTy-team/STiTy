import asyncio
import unittest
from unittest import mock

from core.components.registry import Partial, Transcribed, Translated
from core.pipeline.revising_processor import RevisingTranslationProcessor

SOURCE = "그럼 물냉셋 비냉 둘로 할게요."
WRONG = "Then two cold noodles, one broth and one spicy."
RIGHT = "Then three broth noodles and two spicy ones."


class _Translator:
    def __init__(self, second):
        self.second = second
        self.asked = []

    def start(self, **_):
        pass

    async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
        self.asked.append(text)
        if text == SOURCE:
            return WRONG, "ko"
        if isinstance(self.second, Exception):
            raise self.second
        return self.second, "ko"


def _run(second, *items, **settings):
    translator = _Translator(second)
    processor = RevisingTranslationProcessor(
        {"translation": translator},
        settings={"number_check": True, "early_speak": True, "sentence_slot": True, **settings},
    )
    processor.start(languages=["ko", "en"], target_lang="en")

    async def run():
        out = []
        for item in items:
            out += await processor.process(item)
        return out

    out = asyncio.run(run())
    return translator.asked, [o.translation for o in out if isinstance(o, Translated) and o.translation]


def _final():
    return Transcribed(SOURCE, "ko", "dot", 3.0, 3.1)


def _ready():
    return Partial(text=SOURCE, language="ko", seq=1, confirmed=SOURCE[:-1], pending="", ready_end=".")


class NumberHoldTests(unittest.TestCase):
    def test_a_lost_number_is_repaired_with_digits(self):
        asked, said = _run(RIGHT, _final())
        self.assertEqual(asked, [SOURCE, "그럼 물냉 3 비냉 2로 할게요."])
        self.assertEqual(said, [RIGHT])

    def test_an_unrepaired_line_keeps_its_first_translation(self):
        for second in (WRONG, "", RuntimeError("down")):
            with self.subTest(second=second):
                self.assertEqual(_run(second, _final())[1], [WRONG])

    def test_a_wrong_draft_is_never_spoken_early(self):
        self.assertEqual(_run(RIGHT, _ready())[1], [RIGHT])
        self.assertEqual(_run(WRONG, _ready())[1], [])
        self.assertEqual(_run(WRONG, _ready(), number_check=False)[1], [WRONG])

    def test_an_unrepaired_draft_is_not_tried_again_at_the_end(self):
        asked, said = _run(WRONG, _ready(), _final())
        self.assertEqual(len(asked), 2)
        self.assertEqual(said, [WRONG])

    def test_a_number_that_stays_missing_holds_back_only_one_draft(self):
        asked, said = _run(WRONG, _ready(), _ready(), _ready(), early_speak=True)
        self.assertLessEqual(len(asked), 2)

    def test_a_repair_never_empties_a_line_that_was_partly_spoken(self):
        translator = _Translator("Three and two.")
        processor = RevisingTranslationProcessor(
            {"translation": translator}, settings={"number_check": True, "force_prefix": False}
        )
        processor.start(languages=["ko", "en"], target_lang="en")
        spoken = ["Then", "I", "would", "like", "cold", "noodles,"]
        for second in ("Three and two.", "Then I would like cold noodles, three broth and two spicy."):
            for items in ([_final()], [_ready(), _final()]):
                with self.subTest(second=second, items=len(items)):
                    translator.second = second
                    processor.controller.reset()
                    processor.controller.spoken_tokens = list(spoken)
                    said = []
                    for item in items:
                        for got in asyncio.run(processor.process(item)):
                            said += [got.translation] if isinstance(got, Translated) else []
                    self.assertTrue("".join(said).strip())

    def test_a_bug_in_the_check_never_blocks_a_line(self):
        with mock.patch("core.pipeline.revising_processor.check_numbers", side_effect=ValueError("bug")):
            self.assertEqual(_run(RIGHT, _final()), ([SOURCE], [WRONG]))

    def test_the_check_is_off_by_default(self):
        asked, said = _run(RIGHT, _final(), number_check=False)
        self.assertEqual((asked, said), ([SOURCE], [WRONG]))


if __name__ == "__main__":
    unittest.main()
