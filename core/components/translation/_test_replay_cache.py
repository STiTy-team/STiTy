import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from core.components.translation.api import ApiTranslation
from core.components.translation.replay_cache import CACHE_ENV, ExactTranslationCache, cache_key


class ExactTranslationCacheTests(unittest.TestCase):
    def test_hit_miss_persistence_and_key_invariance(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "cache.sqlite"
            c = ExactTranslationCache(db)
            msgs = [{"role": "user", "content": "안녕하세요"}]
            k1 = cache_key(
                model="deepseek/deepseek-v4.1-flash",
                messages=msgs,
                max_tokens=256,
                reasoning_effort="",
                extra_body={"provider": {"order": ["wafer"]}, "temperature": 0.0},
                allow_empty=False,
            )
            k2 = cache_key(
                model="deepseek/deepseek-v4.1-flash",
                messages=msgs,
                max_tokens=256,
                reasoning_effort="",
                extra_body={"provider": {"order": ["cohere"]}, "temperature": 0.0, "usage": {"include": True}},
                allow_empty=False,
            )
            k_diff = cache_key(
                model="deepseek/deepseek-v4.1-flash",
                messages=msgs,
                max_tokens=256,
                reasoning_effort="",
                extra_body={"temperature": 0.2},
                allow_empty=False,
            )
            self.assertEqual(k1, k2)
            self.assertNotEqual(k1, k_diff)
            self.assertIsNone(c.get(k1))
            c.put(k1, "", allow_empty=False)
            self.assertIsNone(c.get(k1))
            c.put(k1, "Hello")
            self.assertEqual(c.get(k1), "Hello")
            c.close()

            c2 = ExactTranslationCache(db)
            self.assertEqual(c2.get(k1), "Hello")
            c2.close()

    def test_allow_empty_caches_intentional_empty_continuation(self):
        with tempfile.TemporaryDirectory() as td:
            c = ExactTranslationCache(Path(td) / "c.sqlite")
            k = cache_key(
                model="m",
                messages=[{"role": "user", "content": "done"}],
                max_tokens=64,
                reasoning_effort="",
                extra_body={},
                allow_empty=True,
            )
            c.put(k, "", allow_empty=True)
            self.assertEqual(c.get(k), "")
            c.close()


class ApiTranslationCacheIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_api_translation_reuses_exact_cached_reply_and_misses_on_change(self):
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "api.sqlite")
            with patch.dict(os.environ, {CACHE_ENV: db, "OPENROUTER_API_TOKEN": "test-key"}):
                tr = ApiTranslation(
                    ApiTranslation.validate(
                        {
                            "model": "deepseek/deepseek-v4.1-flash",
                            "url": "https://openrouter.ai/api/v1",
                            "key_env": "OPENROUTER_API_TOKEN",
                        },
                        kind="translation",
                    ),
                    cfg=None,
                )
                first_reply = AsyncMock(side_effect=["Hello there.", "Good evening."])
                with patch.object(tr, "_first_reply", first_reply):
                    out1, _ = await tr.translate("안녕하세요", "en", source_lang="ko")
                    out2, _ = await tr.translate("안녕하세요", "en", source_lang="ko")
                    out3, _ = await tr.translate("좋은 저녁이에요", "en", source_lang="ko")
                self.assertEqual(out1, "Hello there.")
                self.assertEqual(out2, "Hello there.")
                self.assertEqual(out3, "Good evening.")
                self.assertEqual(first_reply.await_count, 2)
                self.assertEqual(tr.cache_hits, 1)


if __name__ == "__main__":
    unittest.main()
