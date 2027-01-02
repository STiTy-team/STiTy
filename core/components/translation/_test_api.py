import asyncio
import os
import unittest
from unittest.mock import patch

import httpx

from core.components.translation.api import (
    SPOKEN_REGISTER_NOTE,
    ApiTranslation,
    EmptyReply,
    _strip_stream_prefix,
    strip_spoken_prefix,
    next_provider_first,
    trips_breaker,
)


def _make_api(**settings) -> ApiTranslation:
    tr = ApiTranslation(settings, cfg=None)
    tr.context_turns = settings.get("context_turns", 1)
    tr.strip_punctuation = settings.get("strip_punctuation", False)
    tr.context_on_fragments = settings.get("context_on_fragments", False)
    tr.spoken_register = settings.get("spoken_register", False)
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

    def test_spoken_register_note_is_opt_in(self):
        tr = _make_api(spoken_register=True)
        self.assertIn(SPOKEN_REGISTER_NOTE, tr._system_prompt("BASE"))


class ApiTranslationPrefixTest(unittest.TestCase):
    def test_strip_spoken_prefix_handles_full_partial_char_and_dash(self):
        self.assertEqual(strip_spoken_prefix("We went to", "-"), "")
        self.assertEqual(strip_spoken_prefix("We went to", "We went to the park."), "the park.")
        self.assertEqual(strip_spoken_prefix("We went to the", "to the park today."), "park today.")
        self.assertEqual(strip_spoken_prefix("제가 어제 갔어요.", "갔어요. 정말 좋았어요."), "정말 좋았어요.")
        self.assertEqual(strip_spoken_prefix("Hello,", "world!"), "world!")
        said = "Let's do the examination, and then I'll check your pulse."
        self.assertEqual(strip_spoken_prefix(said, "check your pulse."), "")
        self.assertEqual(
            strip_spoken_prefix(said, "Let's do the examination, and then I'll treat you."), "treat you."
        )
        self.assertEqual(strip_spoken_prefix("I think that", "that would work."), "that would work.")

    def test_repeated_words_are_not_shown_while_the_reply_arrives(self):
        said = "and when a good listing comes"
        shown = [_strip_stream_prefix(said, s) for s in ("good", "good lis", "good listing comes", "good listing comes up")]
        self.assertEqual(shown, ["", "", "", "up"])

    def test_started_translation_is_finished_from_its_last_words(self):
        tr = _make_api(context_turns=1, context_on_fragments=True)
        captured = {}

        async def fake_ask(messages, *, allow_empty=False):
            captured["messages"] = messages
            captured["allow_empty"] = allow_empty
            return "We went to the park today."

        tr._ask = fake_ask
        out, lang = asyncio.run(
            tr.translate("우리 오늘 공원에 갔어요.", "en", "ko", context=["안녕"], prefix="We went to")
        )
        self.assertTrue(captured["allow_empty"])
        self.assertTrue(captured["messages"][1]["content"].endswith('beginning with its last words "We went to".'))
        self.assertEqual((out, lang), ("the park today.", "ko"))


class _FakeLocal:
    def __init__(self, reply="LOCAL", delay=0.0, error=None):
        self.reply = reply
        self.delay = delay
        self.error = error
        self.calls = []

    async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
        self.calls.append((text, target_lang, source_lang, list(context or []), prefix))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.reply, source_lang or "ko"


class LocalFallbackTest(unittest.TestCase):
    def _make_fb(self, local, **fb_opts):
        cfg = {"model": "fake", "preload": False, "fallback_after_sec": 0.05, "breaker_failures": 2, "breaker_probe_sec": 0.05, **fb_opts}
        tr = _make_api(local_fallback=cfg)
        tr.model = tr.fallback_model = "m"
        tr.failed = 0
        tr.calls = 0
        tr._local = local
        return tr

    def test_off_by_default_returns_empty_on_error(self):
        tr = _make_api()
        tr.failed = 0

        async def fail(_messages, *, allow_empty=False):
            raise httpx.ConnectError("down")

        tr._ask = fail
        self.assertEqual(asyncio.run(tr.translate("안녕.", "en", "ko")), ("", ""))
        self.assertFalse(tr.degraded)
        self.assertEqual(tr.fallback_calls, 0)

    def test_fast_failure_falls_back_and_handles_402_and_midline_prefix(self):
        local = _FakeLocal(reply="We went to the park today.")
        tr = self._make_fb(local)

        async def fail_402(_messages, *, allow_empty=False):
            req = httpx.Request("POST", "http://x")
            raise httpx.HTTPStatusError("402", request=req, response=httpx.Response(402, request=req))

        tr._ask = fail_402
        out, lang = asyncio.run(tr.translate("우리 공원에 갔어요.", "en", "ko", prefix="We went to"))
        self.assertEqual((out, lang), ("the park today.", "ko"))
        self.assertEqual(tr.fallback_calls, 1)
        self.assertEqual(local.calls[0][4], "We went to")

    def test_silent_hang_races_local_after_timeout_without_waiting(self):
        local = _FakeLocal(reply="Fast local reply.", delay=0.01)
        tr = self._make_fb(local, fallback_after_sec=0.04)

        async def hang(_messages, *, allow_empty=False):
            await asyncio.sleep(5.0)
            return "Too late"

        tr._ask = hang

        async def run():
            t0 = asyncio.get_running_loop().time()
            res = await tr.translate("지금 출발할게요.", "en", "ko")
            return res, asyncio.get_running_loop().time() - t0

        res, dt = asyncio.run(run())
        self.assertEqual(res, ("Fast local reply.", "ko"))
        self.assertLess(dt, 0.25)
        self.assertEqual(tr.fallback_calls, 1)

    def test_circuit_breaker_opens_skips_api_and_recovers_on_probe(self):
        local = _FakeLocal(reply="LOCAL")
        tr = self._make_fb(local, breaker_failures=2, breaker_probe_sec=0.03)
        api_calls = 0
        api_up = False

        async def ask(_messages, *, allow_empty=False):
            nonlocal api_calls
            api_calls += 1
            if not api_up:
                raise httpx.ConnectError("down")
            return "CLOUD"

        async def chat(_messages, _model, *, allow_empty=False, elsewhere=False):
            if not api_up:
                raise httpx.ConnectError("down")
            return "CLOUD"

        tr._ask = ask
        tr._chat = chat

        async def run():
            nonlocal api_up
            r1 = await tr.translate("첫째.", "en", "ko")
            self.assertFalse(tr.degraded)
            r2 = await tr.translate("둘째.", "en", "ko")
            self.assertTrue(tr.degraded)
            r3 = await tr.translate("셋째.", "en", "ko")
            self.assertEqual(api_calls, 2)
            api_up = True
            await asyncio.sleep(0.05)
            r4 = await tr.translate("넷째.", "en", "ko")
            await asyncio.sleep(0.03)
            self.assertFalse(tr.degraded)
            r5 = await tr.translate("다섯째.", "en", "ko")
            return r1, r2, r3, r4, r5

        r1, r2, r3, r4, r5 = asyncio.run(run())
        self.assertEqual([r[0] for r in (r1, r2, r3, r4, r5)], ["LOCAL", "LOCAL", "LOCAL", "LOCAL", "CLOUD"])
        self.assertEqual(tr.fallback_calls, 4)

    def test_concurrent_inflight_commit_wakes_when_breaker_opens(self):
        local = _FakeLocal(reply="LOCAL", delay=0.01)
        tr = self._make_fb(local, fallback_after_sec=2.0, breaker_failures=1)

        async def hang(_messages, *, allow_empty=False):
            await asyncio.sleep(5.0)
            return "LATE"

        tr._ask = hang

        async def run():
            t0 = asyncio.get_running_loop().time()
            inflight = asyncio.create_task(tr.translate("기다리는 문장.", "en", "ko"))
            await asyncio.sleep(0.02)
            tr._record_api_failure("peer_failed")
            res = await inflight
            return res, asyncio.get_running_loop().time() - t0

        res, dt = asyncio.run(run())
        self.assertEqual(res, ("LOCAL", "ko"))
        self.assertLess(dt, 0.25)

    def test_local_oom_returns_empty_without_crashing(self):
        local = _FakeLocal(error=RuntimeError("CUDA out of memory"))
        tr = self._make_fb(local)

        async def fail(_messages, *, allow_empty=False):
            raise httpx.ConnectError("down")

        tr._ask = fail
        self.assertEqual(asyncio.run(tr.translate("오류 테스트.", "en", "ko")), ("", ""))
        self.assertEqual(tr.fallback_calls, 0)

    def test_slow_cancel_counts_toward_breaker_fast_cancel_does_not(self):
        local = _FakeLocal(reply="LOCAL", delay=0.2)
        tr = self._make_fb(local, fallback_after_sec=0.05, breaker_failures=1)

        async def hang(_messages, *, allow_empty=False):
            await asyncio.sleep(5.0)
            return "LATE"

        tr._ask = hang

        async def run():
            t_fast = asyncio.create_task(tr.translate("짧은 취소.", "en", "ko"))
            await asyncio.sleep(0.01)
            t_fast.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t_fast
            self.assertFalse(tr.degraded)
            t_slow = asyncio.create_task(tr.translate("느린 취소.", "en", "ko"))
            await asyncio.sleep(0.06)
            t_slow.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t_slow
            self.assertTrue(tr.degraded)

        asyncio.run(run())

    def test_failed_local_load_disables_fallback_and_still_uses_api(self):
        tr = _make_api(local_fallback={"model": "bad", "preload": False, "breaker_failures": 1})
        tr.model = tr.fallback_model = "m"
        tr.failed = 0

        async def broken_load(self_local):
            raise RuntimeError("weights missing")

        api_calls = 0

        async def ask(_messages, *, allow_empty=False):
            nonlocal api_calls
            api_calls += 1
            if api_calls == 1:
                raise httpx.ConnectError("brief blip")
            return "CLOUD_BACK"

        tr._ask = ask
        with patch("core.components.translation.local.LocalTranslation.load", broken_load):
            r1 = asyncio.run(tr.translate("첫 문장.", "en", "ko"))
            self.assertTrue(tr._fallback_disabled)
            self.assertFalse(tr.degraded)
            r2 = asyncio.run(tr.translate("둘째 문장.", "en", "ko"))
        self.assertEqual(r1, ("", ""))
        self.assertEqual(r2, ("CLOUD_BACK", "ko"))
        self.assertEqual(api_calls, 2)

    def _with_loads(self, working: set, **fb_opts):
        tr = _make_api(local_fallback={"model": "m", "device": "cuda", "quant": "fast_fp8", **fb_opts})
        tried = []
        ApiTranslation.no_room_for.clear()
        self.addCleanup(ApiTranslation.no_room_for.clear)

        async def load(local):
            tried.append(local.settings["quant"])
            if local.settings["quant"] not in working:
                raise RuntimeError("CUDA out of memory")

        with patch("core.components.translation.local.LocalTranslation.load", load):
            local = asyncio.run(tr._ensure_local())
        return tr, local, tried

    def test_the_cpu_takes_over_when_the_gpu_backup_does_not_fit(self):
        tr, local, tried = self._with_loads({"cpu_q4"}, cpu_backup=True)
        self.assertEqual(tried, ["fast_fp8", "cpu_q4"])
        self.assertEqual(local.settings["device"], "cpu")
        self.assertFalse(tr._fallback_disabled)

    def test_a_gpu_that_was_too_full_is_not_tried_again_for_the_next_conversation(self):
        tried = []

        async def load(local):
            tried.append(local.settings["quant"])
            if local.settings["quant"] == "fast_fp8":
                raise RuntimeError("CUDA out of memory")

        ApiTranslation.no_room_for.clear()
        self.addCleanup(ApiTranslation.no_room_for.clear)
        fallback = {"model": "m", "device": "cuda", "quant": "fast_fp8", "cpu_backup": True}
        with patch("core.components.translation.local.LocalTranslation.load", load):
            for _ in range(2):
                self.assertIsNotNone(asyncio.run(_make_api(local_fallback=fallback)._ensure_local()))
        self.assertEqual(tried, ["fast_fp8", "cpu_q4", "cpu_q4"])

    def test_without_a_key_everything_is_translated_on_this_computer(self):
        async def load(local):
            pass

        async def say(local, text, target, source=None, context=None, prefix="", on_delta=None):
            return f"{prefix} [{text}]".strip(), source

        async def run():
            tr = ApiTranslation(
                {"model": "cloud", "key_env": "NO_SUCH_KEY", "local_fallback": {"model": "m", "device": "cpu", "quant": "cpu_q4"}},
                cfg=None,
            )
            await tr.load()
            tr._ask = tr._chat_stream = None
            plain = await tr.translate("하나", "en", "ko")
            went_on = await tr.translate("하나 둘", "en", "ko", prefix="one")
            await tr.close()
            return plain, went_on

        local = "core.components.translation.local.LocalTranslation"
        for key in ({}, {"NO_SUCH_KEY": " "}):
            with patch.dict(os.environ, key), patch(f"{local}.load", load), patch(f"{local}.translate", say):
                self.assertEqual(asyncio.run(run()), (("[하나]", "ko"), ("[하나 둘]", "ko")))

    def test_a_missing_key_stops_the_start_only_without_a_local_translator(self):
        from core.components.needs import Level, Missing

        cloud = {"model": "cloud", "key_env": "NO_SUCH_KEY"}
        both = {**cloud, "local_fallback": {"model": "m"}}
        stop = [Missing(Level.STOP, "no model.", "get it")]
        levels = lambda settings: [m.level for m in ApiTranslation.needs(settings)]
        self.assertEqual(levels(cloud), [Level.STOP])
        with patch("core.components.translation.local.LocalTranslation.needs", lambda settings: []):
            self.assertEqual(levels(both), [Level.WARN])
        with patch("core.components.translation.local.LocalTranslation.needs", lambda settings: stop):
            self.assertEqual(levels(both), [Level.STOP, Level.STOP])

    def test_the_cpu_is_left_alone_when_the_gpu_backup_fits(self):
        _, local, tried = self._with_loads({"fast_fp8", "cpu_q4"}, cpu_backup=True)
        self.assertEqual((tried, local.settings["device"]), (["fast_fp8"], "cuda"))

    def test_no_cpu_backup_unless_asked_for(self):
        tr, local, tried = self._with_loads({"cpu_q4"})
        self.assertEqual((tried, local), (["fast_fp8"], None))
        self.assertTrue(tr._fallback_disabled)

    def test_the_fallback_is_off_when_neither_loads(self):
        tr, local, tried = self._with_loads(set(), cpu_backup=True)
        self.assertEqual((len(tried), local), (2, None))
        self.assertTrue(tr._fallback_disabled)

    def test_single_request_error_during_race_counts_only_once(self):
        local = _FakeLocal(reply="LOCAL", delay=0.05)
        tr = self._make_fb(local, fallback_after_sec=0.02, breaker_failures=2)

        async def delayed_error(_messages, *, allow_empty=False):
            await asyncio.sleep(0.035)
            raise httpx.ConnectError("down")

        tr._ask = delayed_error
        out, lang = asyncio.run(tr.translate("한 번만 세야 해요.", "en", "ko"))
        self.assertEqual((out, lang), ("LOCAL", "ko"))
        self.assertEqual(tr._consecutive_failures, 1)
        self.assertFalse(tr.degraded)

    def test_local_wrapper_handles_seq2seq_without_prefix_arg(self):
        from core.components.translation.local import LocalTranslation

        class Seq2SeqStub:
            async def translate(self, text, target_code, source_code=None, context=None):
                return "We went to the park today.", source_code or "ko"

        local = LocalTranslation({"model": "google/madlad400-3b-mt"}, cfg=None)
        local.translator = Seq2SeqStub()
        tr = self._make_fb(local)

        async def fail(_messages, *, allow_empty=False):
            raise httpx.ConnectError("down")

        tr._ask = fail
        out, lang = asyncio.run(tr.translate("우리 공원에 갔어요.", "en", "ko", prefix="We went to"))
        self.assertEqual((out, lang), ("the park today.", "ko"))

    def test_room_topic_and_glossary_are_opt_in_and_updatable(self):
        tr = ApiTranslation({"model": "m"}, cfg=None)
        tr.strip_punctuation = False
        tr.context_turns = 1
        plain = tr._prompt("안녕하세요.", "en", "ko", [])
        self.assertNotIn("Conversation topic:", plain[1]["content"])
        self.assertNotIn("Preferred terms", plain[1]["content"])

        tr.set_context(topic="Seoul business dinner", glossary=["SRT", "Suseo Station", "second round (2차)"])
        with_ctx = tr._prompt("수서역에서 출발해요.", "en", "ko", [])
        self.assertIn("Conversation topic: Seoul business dinner", with_ctx[1]["content"])
        self.assertIn("SRT, Suseo Station, second round (2차)", with_ctx[1]["content"])

        tr.start(topic="", glossary=[])
        cleared = tr._prompt("수서역에서 출발해요.", "en", "ko", [])
        self.assertNotIn("Conversation topic:", cleared[1]["content"])
        self.assertNotIn("Preferred terms", cleared[1]["content"])

    def test_local_translation_and_hymt_prompt_support_topic_glossary_and_streaming(self):
        from core.components.translation.local import LocalTranslation
        from core.translator.local_translator import HyMTTranslator

        hymt = HyMTTranslator(model_name="tencent/Hy-MT2-1.8B", quant="fast_fp8")
        plain = hymt._messages("이 차 없습니다.", "en", "ko", [])
        self.assertNotIn("[Background Information]", plain[0]["content"])
        with_gloss = hymt._messages(
            "이 차 없습니다.",
            "en",
            "ko",
            [],
            topic="After-work dinner",
            glossary=["2차 (second round)"],
        )
        self.assertIn("[Background Information]", with_gloss[0]["content"])
        self.assertIn("Conversation topic: After-work dinner", with_gloss[0]["content"])
        self.assertIn("2차 (second round)", with_gloss[0]["content"])

        seen_calls = []

        class StreamLocalStub:
            async def translate(
                self,
                text,
                target_code,
                source_code=None,
                context=None,
                prefix="",
                topic="",
                glossary=None,
                on_delta=None,
            ):
                seen_calls.append((topic, tuple(glossary or ()), on_delta is not None))
                if on_delta is not None:
                    on_delta("Oh, I can't")
                    on_delta("Oh, I can't do a second round.")
                return "Oh, I can't do a second round.", source_code or "ko"

        local = LocalTranslation({"model": "tencent/Hy-MT2-1.8B", "stream_drafts": True}, cfg=None)
        local.translator = StreamLocalStub()
        local.set_context(topic="After-work dinner", glossary=["2차 (second round)"])
        deltas = []
        out, lang = asyncio.run(local.translate("이 차 없습니다.", "en", "ko", on_delta=deltas.append))
        self.assertEqual((out, lang), ("Oh, I can't do a second round.", "ko"))
        self.assertEqual(seen_calls[-1], ("After-work dinner", ("2차 (second round)",), True))
        self.assertEqual(deltas, ["Oh, I can't", "Oh, I can't do a second round."])

    def test_api_stream_drafts_parses_sse_and_strips_think_and_prefix(self):
        import tempfile
        from pathlib import Path

        class FakeStreamResponse:
            def raise_for_status(self):
                return None

            async def aiter_lines(self):
                for line in (
                    ": OPENROUTER PROCESSING",
                    'data: {"choices":[{"delta":{"content":"<th"}}]}',
                    'data: {"choices":[{"delta":{"content":"ink>check"}}]}',
                    'data: {"choices":[{"delta":{"content":"</think>We"}}]}',
                    'data: {"choices":[{"delta":{"content":" went to"}}]}',
                    'data: {"choices":[{"delta":{"content":" the park."}}]}',
                    'data: {"provider":"wafer","usage":{"prompt_tokens":10,"completion_tokens":5,"cost":0.0001},"choices":[{"delta":{},"finish_reason":"stop"}]}',
                    "data: [DONE]",
                ):
                    yield line

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class FakeClient:
            def stream(self, method, url, json):
                self.last_json = json
                return FakeStreamResponse()

        with tempfile.TemporaryDirectory() as tmpdir:
            tr = ApiTranslation({"model": "m", "stream_drafts": True}, cfg=None)
            tr.url = "https://example.invalid/v1"
            tr.model = "m"
            tr.reasoning_effort = ""
            tr.context_turns = 1
            tr.max_tokens = 64
            tr.extra_body = {"usage": {"include": True}}
            tr.strip_punctuation = False
            tr.calls = 0
            tr.failed = 0
            tr.cost_usd = 0.0
            tr.usage_path = Path(tmpdir) / "usage.jsonl"
            tr.client = FakeClient()

            deltas = []
            out, lang = asyncio.run(
                tr.translate("우리 공원에 갔어요.", "en", "ko", prefix="We went", on_delta=deltas.append)
            )
            self.assertTrue(tr.client.last_json["stream"])
            self.assertEqual((out, lang), ("to the park.", "ko"))
            self.assertNotIn("<th", deltas)
            self.assertNotIn("We", deltas)
            self.assertEqual(deltas[-1], "to the park.")
            self.assertEqual(tr.calls, 1)

    def test_stream_drains_after_done_and_uses_per_phase_timeouts(self):
        import tempfile
        from pathlib import Path

        drained = False

        class DrainingResponse:
            def raise_for_status(self):
                return None

            async def aiter_lines(self):
                nonlocal drained
                for piece in ("One ", "two ", "three."):
                    await asyncio.sleep(0.03)
                    yield f'data: {{"choices":[{{"delta":{{"content":"{piece}"}}}}]}}'
                yield "data: [DONE]"
                yield ""
                drained = True

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class FakeClient:
            def stream(self, method, url, json):
                return DrainingResponse()

        with tempfile.TemporaryDirectory() as tmpdir:
            tr = ApiTranslation(
                {
                    "model": "m",
                    "stream_drafts": True,
                    "local_fallback": {"model": "fake", "preload": False, "fallback_after_sec": 0.06},
                },
                cfg=None,
            )
            tr.url = "https://example.invalid/v1"
            tr.model = "m"
            tr.reasoning_effort = ""
            tr.context_turns = 1
            tr.max_tokens = 64
            tr.extra_body = {}
            tr.strip_punctuation = False
            tr.calls = 0
            tr.failed = 0
            tr.cost_usd = 0.0
            tr.usage_path = Path(tmpdir) / "usage.jsonl"
            tr.client = FakeClient()

            deltas = []
            out, _ = asyncio.run(tr.translate("하나 둘 셋.", "en", "ko", on_delta=deltas.append))
            self.assertEqual(out, "One two three.")
            self.assertTrue(drained)
            self.assertEqual(tr.fallback_calls, 0)

    def test_trips_breaker_skips_400_and_empty_reply(self):
        req = httpx.Request("POST", "http://x")
        err_400 = httpx.HTTPStatusError("400", request=req, response=httpx.Response(400, request=req))
        err_422 = httpx.HTTPStatusError("422", request=req, response=httpx.Response(422, request=req))
        err_402 = httpx.HTTPStatusError("402", request=req, response=httpx.Response(402, request=req))
        err_503 = httpx.HTTPStatusError("503", request=req, response=httpx.Response(503, request=req))
        self.assertFalse(trips_breaker(err_400))
        self.assertFalse(trips_breaker(err_422))
        self.assertFalse(trips_breaker(EmptyReply("empty")))
        self.assertTrue(trips_breaker(err_402))
        self.assertTrue(trips_breaker(err_503))
        self.assertTrue(trips_breaker(httpx.ConnectError("down")))

    def test_raise_on_error_surfaces_translation_failed_for_finals(self):
        from core.components.translation.base import TranslationFailed

        tr = _make_api()
        tr.failed = 0

        async def fail_402(_messages, *, allow_empty=False):
            req = httpx.Request("POST", "http://x")
            raise httpx.HTTPStatusError("402", request=req, response=httpx.Response(402, request=req))

        tr._ask = fail_402
        self.assertEqual(asyncio.run(tr.translate("안녕.", "en", "ko")), ("", ""))
        with self.assertRaises(TranslationFailed):
            asyncio.run(tr.translate("안녕.", "en", "ko", raise_on_error=True))
        self.assertEqual(tr.failed, 2)

    def test_without_reasoning_preserves_trailing_quoted_phrase(self):
        from core.components.translation.local_qwen_3_5_4b.translator import without_reasoning

        self.assertEqual(without_reasoning('"Hello world."'), "Hello world.")
        self.assertEqual(
            without_reasoning('Back then, just "hello."'),
            'Back then, just "hello."',
        )
        self.assertEqual(
            without_reasoning('<think>ok</think>She said, "hi."'),
            'She said, "hi."',
        )
        self.assertEqual(
            without_reasoning('"Imgeum" sounds like "king"'),
            '"Imgeum" sounds like "king"',
        )
