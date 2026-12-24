import asyncio
import unittest
from unittest.mock import patch

import httpx

from core.components.translation.api import (
    PREFIX_NOTE,
    SPOKEN_REGISTER_NOTE,
    ApiTranslation,
    strip_spoken_prefix,
    next_provider_first,
)


def _make_api(**settings) -> ApiTranslation:
    tr = ApiTranslation(settings, cfg=None)
    tr.context_turns = settings.get("context_turns", 1)
    tr.strip_punctuation = settings.get("strip_punctuation", False)
    tr.context_on_fragments = settings.get("context_on_fragments", False)
    tr.bilingual_history = settings.get("bilingual_history", False)
    tr.spoken_register = settings.get("spoken_register", False)
    tr.start()
    return tr


class SecondTryTest(unittest.TestCase):
    def ask(self, replies, patience=0.02):
        tr = _make_api(**({"second_try_after_sec": patience} if patience else {}))
        tr.model = tr.fallback_model = "m"
        finished, asked = [], []

        async def chat(messages, model, *, allow_empty=False, elsewhere=False):
            self.assertEqual(elsewhere, bool(asked))
            delay, reply = replies[len(asked)]
            asked.append(reply)
            await asyncio.sleep(delay)
            finished.append(reply)
            if isinstance(reply, Exception):
                raise reply
            return reply

        async def run():
            tr._chat = chat
            answer = await tr._first_reply([], allow_empty=False)
            if tr._requests:
                await asyncio.wait(tr._requests)
            return answer

        return asyncio.run(run()), len(asked), len(finished)

    def test_a_quick_reply_is_asked_once(self):
        self.assertEqual(self.ask([(0, "quick")]), ("quick", 1, 1))

    def test_a_slow_reply_is_overtaken_and_still_finishes_so_its_cost_is_logged(self):
        self.assertEqual(self.ask([(0.2, "slow"), (0.01, "second")]), ("second", 2, 2))

    def test_the_first_reply_wins_when_the_second_fails(self):
        self.assertEqual(self.ask([(0.06, "slow"), (0, RuntimeError("busy"))]), ("slow", 2, 2))

    def test_the_backup_request_puts_the_next_provider_first(self):
        body = {"temperature": 0.0, "provider": {"order": ["a", "b"], "allow_fallbacks": True}}
        self.assertEqual(next_provider_first(body)["provider"], {"order": ["b", "a"], "allow_fallbacks": True})
        self.assertEqual(body["provider"]["order"], ["a", "b"])
        self.assertEqual(next_provider_first({"temperature": 0.0}), {"temperature": 0.0})

    def test_off_by_default(self):
        self.assertEqual(self.ask([(0.05, "slow"), (0, "second")], patience=None), ("slow", 1, 1))


class KeepTryingTest(unittest.TestCase):
    def ask(self, errors, keep_trying):
        tr = _make_api(keep_trying_sec=keep_trying)
        tr.model = tr.fallback_model = "m"
        asked = []

        async def chat(messages, model, *, allow_empty=False, elsewhere=False):
            asked.append(elsewhere)
            if len(asked) <= len(errors):
                raise errors[len(asked) - 1]
            return "ok"

        async def no_wait(_):
            pass

        tr._chat = chat
        with patch("core.components.translation.api.asyncio.sleep", no_wait):
            try:
                return asyncio.run(tr._ask([])), asked
            except Exception as e:  # noqa: BLE001
                return type(e).__name__, asked

    def refused(self, status):
        request = httpx.Request("POST", "http://x")
        return httpx.HTTPStatusError("refused", request=request, response=httpx.Response(status, request=request))

    def test_a_network_drop_is_outlasted_and_providers_alternate(self):
        self.assertEqual(self.ask([httpx.ConnectError("no network")] * 4, 10.0), ("ok", [False, True, False, True, False]))

    def test_two_tries_when_told_not_to_keep_trying(self):
        self.assertEqual(self.ask([httpx.ConnectError("no network")] * 4, 0.0), ("ConnectError", [False, True]))

    def test_a_refusal_that_will_not_pass_is_not_repeated(self):
        self.assertEqual(self.ask([self.refused(402)] * 4, 10.0), ("HTTPStatusError", [False, True]))
        self.assertEqual(self.ask([self.refused(503)] * 3, 10.0)[0], "ok")


class ApiTranslationContextRegisterTest(unittest.TestCase):
    def test_defaults_preserve_existing_behavior(self):
        tr = _make_api(context_turns=2)
        self.assertEqual(tr._turns_to_show("trailing fragment", ["t1", "t2"]), [])
        self.assertEqual(tr._turns_to_show("complete.", ["t1", "t2"]), ["t1", "t2"])
        self.assertNotIn(SPOKEN_REGISTER_NOTE, tr._system_prompt("BASE"))

    def test_context_on_fragments_keeps_history(self):
        tr = _make_api(context_turns=3, context_on_fragments=True)
        self.assertEqual(tr._turns_to_show("trailing fragment", ["a", "b", "c", "d"]), ["b", "c", "d"])

    def test_bilingual_history_formats_prior_translations_and_resets_on_start(self):
        tr = _make_api(context_turns=3, context_on_fragments=True, bilingual_history=True)
        tr._seen_translations["Hello there."] = "안녕하세요."
        msgs = tr._prompt("How are you?", "ko", "en", ["네, 반갑습니다.", "Hello there."])
        user = msgs[1]["content"]
        self.assertIn("- 네, 반갑습니다.", user)
        self.assertIn("- Hello there. => 안녕하세요.", user)
        tr.start()
        self.assertEqual(tr._seen_translations, {})

    def test_spoken_register_note_is_opt_in(self):
        tr = _make_api(spoken_register=True)
        self.assertIn(SPOKEN_REGISTER_NOTE, tr._system_prompt("BASE"))

    def test_translate_records_bilingual_history(self):
        tr = _make_api(context_turns=2, bilingual_history=True)

        async def fake_ask(_messages):
            return "안녕하세요."

        tr._ask = fake_ask
        out, lang = asyncio.run(tr.translate("Hello.", "ko", "en", context=[]))
        self.assertEqual((out, lang), ("안녕하세요.", "en"))
        self.assertEqual(tr._seen_translations["Hello."], "안녕하세요.")


class ApiTranslationPrefixTest(unittest.TestCase):
    def test_strip_spoken_prefix_handles_full_partial_char_and_dash(self):
        self.assertEqual(strip_spoken_prefix("We went to", "-"), "")
        self.assertEqual(strip_spoken_prefix("We went to", "We went to the park."), "the park.")
        self.assertEqual(strip_spoken_prefix("We went to the", "to the park today."), "park today.")
        self.assertEqual(strip_spoken_prefix("제가 어제 갔어요.", "갔어요. 정말 좋았어요."), "정말 좋았어요.")
        self.assertEqual(strip_spoken_prefix("Hello,", "world!"), "world!")

    def test_translate_with_prefix_uses_continuation_prompt_and_strips_repeat(self):
        tr = _make_api(context_turns=1, context_on_fragments=True, bilingual_history=True)
        captured = {}

        async def fake_ask(messages, *, allow_empty=False):
            captured["messages"] = messages
            captured["allow_empty"] = allow_empty
            return "went to the park today."

        tr._ask = fake_ask
        out, lang = asyncio.run(
            tr.translate("우리 오늘 공원에 갔어요.", "en", "ko", context=["안녕"], prefix="We went to")
        )
        self.assertTrue(captured["allow_empty"])
        self.assertIn(PREFIX_NOTE, captured["messages"][0]["content"])
        self.assertIn("Already spoken in English", captured["messages"][1]["content"])
        self.assertEqual((out, lang), ("the park today.", "ko"))
        self.assertEqual(tr._seen_translations, {})
