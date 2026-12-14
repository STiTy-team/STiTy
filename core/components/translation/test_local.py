import asyncio
import unittest

from core.components.translation.local import LocalTranslation
from core.translator.local_translator import make_translator


class ContextTurnsTest(unittest.TestCase):
    def test_unset_by_default(self):
        settings = LocalTranslation.validate({"model": "tencent/Hy-MT2-1.8B"}, kind="translation")
        self.assertNotIn("context_turns", settings)

    def test_read_as_a_count(self):
        self.assertEqual(LocalTranslation.validate({"context_turns": "2"}, kind="translation")["context_turns"], 2)

    def test_negative_is_rejected(self):
        with self.assertRaises(ValueError):
            LocalTranslation.validate({"context_turns": -1}, kind="translation")

    def test_reaches_the_translator_window(self):
        self.assertEqual(make_translator("tencent/Hy-MT2-1.8B", quant="none").context_window, 1)
        self.assertEqual(make_translator("tencent/Hy-MT2-1.8B", quant="none", context_window=0).context_window, 0)
        make_translator("facebook/nllb-200-distilled-600M", context_window=3)

    def test_zero_turns_sends_no_context(self):
        translator = make_translator("tencent/Hy-MT2-1.8B", quant="none", context_window=0)
        seen = {}

        def fake(text, target, source, context):
            seen["context"] = context
            return "ok"

        translator._translate_sync = fake
        asyncio.run(translator.translate("네, 이쪽으로 앉으세요.", "en", "ko", context=["몇 분이세요?"]))
        self.assertEqual(seen["context"], [])

    def test_two_turns_send_the_last_two(self):
        translator = make_translator("tencent/Hy-MT2-1.8B", quant="none", context_window=2)
        seen = {}

        def fake(text, target, source, context):
            seen["context"] = context
            return "Yes, please sit here."

        translator._translate_sync = fake
        asyncio.run(translator.translate("네, 이쪽으로 앉으세요.", "en", "ko", context=["a.", "b.", "c."]))
        self.assertEqual(seen["context"], ["b.", "c."])
