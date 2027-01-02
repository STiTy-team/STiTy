import asyncio
import unittest
from unittest.mock import AsyncMock

from core.components.translation.clean_text import (
    LineCleaner,
    is_safe_clean,
    needs_clean,
    parse_clean_reply,
)


class CleanTextTests(unittest.TestCase):
    def test_is_safe_clean_accepts_grammatical_repairs(self):
        self.assertTrue(
            is_safe_clean(
                "And Spanish, I first learned it in 2015, and, um... I went to Ecuador for about three months.",
                "And Spanish, I first learned it in 2015, and I went to Ecuador for about three months.",
                "en",
            )
        )
        self.assertTrue(
            is_safe_clean(
                "어 근데 이제 어느 정도 가능하지만 어느 정도 가능하지만 자신이 없어.",
                "근데 이제 어느 정도 가능하지만 자신이 없어.",
                "ko",
            )
        )

    def test_is_safe_clean_blocks_fact_negation_question_and_quote_bugs(self):
        # Same or empty
        self.assertFalse(is_safe_clean("Hello world.", "same", "en"))
        self.assertFalse(is_safe_clean("Hello world.", "Hello world.", "en"))
        # Negation flipped
        self.assertFalse(is_safe_clean("I don't have time.", "I have time.", "en"))
        self.assertFalse(is_safe_clean("시간이 없어요.", "시간이 있어요.", "ko"))
        # Number dropped or altered
        self.assertFalse(is_safe_clean("It took 20 hours.", "It took 2 hours.", "en"))
        self.assertFalse(is_safe_clean("한 3개월 동안 갔어.", "한 4개월 동안 갔어.", "ko"))
        # Question mark changed
        self.assertFalse(is_safe_clean("Is it ready?", "It is ready.", "en"))
        # Too short or too long
        self.assertFalse(is_safe_clean("This is a fairly long sentence with many words.", "Short.", "en"))
        # Script changed
        self.assertFalse(is_safe_clean("안녕하세요 여러분.", "Hello everyone.", "ko"))
        # Introduces odd quotes
        self.assertFalse(is_safe_clean("He said hello.", 'He said "hello.', "en"))

    def test_needs_clean_trouble_gate(self):
        self.assertFalse(needs_clean("오늘 날씨 좋네요.", "The weather is nice today."))
        self.assertTrue(needs_clean("오늘 날씨 좋네요.", "The weather is nice today.", had_early_pieces=True))
        self.assertTrue(needs_clean("어 오늘 날씨 좋네요.", "The weather is nice today."))
        self.assertTrue(needs_clean("오늘 날씨 좋네요.", "The weather is... nice today."))
        self.assertTrue(needs_clean("오늘 날씨 좋네요.", "A little Korean. and a little Thai."))
        self.assertFalse(needs_clean("어 오늘 날씨 좋네요.", "Uh, nice.", unclear=True))
        self.assertFalse(needs_clean("어 오늘 날씨 좋네요.", "Uh, nice.", sung=True))

    def test_parse_clean_reply_handles_fences_and_invalid_json(self):
        self.assertEqual(
            parse_clean_reply('```json\n{"source": "same", "translation": "Fixed."}\n```'),
            ("same", "Fixed."),
        )
        self.assertIsNone(parse_clean_reply("not json"))

    def test_line_cleaner_returns_safe_fields_only(self):
        cleaner = object.__new__(LineCleaner)
        cleaner._api = type("Stub", (), {"model": "deepseek/deepseek-v4.1-flash"})()
        cleaner._api._chat = AsyncMock(
            return_value='{"source": "그래서 휴학을 하고 에콰도르에 갔어.", "translation": "I took a leave of absence."}'
        )
        # Translation drops "and went to Ecuador" -> length ratio 26/77 = 0.34 -> rejected, source accepted!
        res = asyncio.run(
            cleaner.clean(
                "그래서 음 이 마음이 생겼고 그래서 휴학을 하고 에콰도르에 갔어.",
                "So, um, this feeling, came about, so I took a leave of absence and went to Ecuador.",
                source_lang="ko",
                target_lang="en",
                had_early_pieces=True,
            )
        )
        self.assertIsNotNone(res)
        self.assertTrue(res.source_changed)
        self.assertFalse(res.translation_changed)
        self.assertEqual(res.source, "그래서 휴학을 하고 에콰도르에 갔어.")


if __name__ == "__main__":
    unittest.main()
