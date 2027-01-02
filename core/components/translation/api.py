import asyncio
import gc
import json
import os
import re
import sys
import time
import traceback
from collections.abc import Coroutine
from pathlib import Path

from core.errors import ConfigError
from core.utils import logging

from .. import needs
from . import translators, usage
from .base import TranslationFailed, Translator
from .local_qwen_3_5_4b.translator import (SYSTEM_PROMPT, ends_a_sentence,
                                           language_name, without_reasoning)
from .replay_cache import ExactTranslationCache, cache_key

log = logging.getLogger(__name__)

DEFAULT_URL = "https://gw.letsur.ai/v1"
DEFAULT_KEY_ENV = "LETSUR_API_KEY"
DEFAULT_USAGE_PATH = "translation_usage.jsonl"
USAGE_LOG_EVERY = 20
PUNCTUATION = re.compile(r"[.,!?;:…。、？！]+")

SPEECH_NOTE = (
    "The line comes from live speech recognition, so it may contain misheard words that sound "
    "like the intended ones. Translate what the speaker most plausibly meant, using the "
    "conversation for clues.")
NO_PUNCTUATION_NOTE = (
    "Punctuation has been removed from the speech. Infer whether each line is a question, a "
    "statement or a request from its wording and the conversation, and punctuate your "
    "translation accordingly.")
SPOKEN_REGISTER_NOTE = (
    "Produce natural spoken interpretation, not stiff textbook phrasing. Match the speaker's "
    "tone and translate idioms by intended meaning. When translating into Korean, default to "
    "natural polite spoken Korean (해요체), keep the politeness level consistent across turns, "
    "and avoid stiff literal pronouns like '당신' or '나는' when natural Korean omits or softens them.")
STARTED_NOTE = (
    "The translation has already been started and its beginning cannot be changed:\n{spoken}\n\n"
    "Write only the end of the whole translation, beginning with its last words \"{last}\".")
NON_WORD = re.compile(r"[^\w]")
MIN_CHAR_OVERLAP = 4
MIN_WORDS_RESTARTED = 3
WORDS_TO_START_FROM = 3
_SINGLE_OVERLAP_STOPWORDS = frozenset(
    {
        "the", "and", "that", "this", "for", "with", "from", "but", "not",
        "are", "was", "were", "have", "has", "had", "can", "will", "you",
        "your", "her", "his", "our", "its", "one", "all", "just", "very",
        "also", "then", "than", "when", "what", "who", "how",
    }
)


def _norm_tok(token: str) -> str:
    return NON_WORD.sub("", token.lower())


_THINK_PREFIXES = ("<", "<t", "<th", "<thi", "<thin", "<think")


def _clean_stream_partial(raw: str) -> str | None:
    if raw.count("<think>") > raw.count("</think>"):
        return None
    stripped = without_reasoning(raw)
    tail = stripped.rstrip()
    if any(tail.endswith(p) for p in _THINK_PREFIXES):
        return None
    return stripped


def _strip_stream_prefix(spoken: str, partial: str) -> str:
    clean = partial.strip()
    if not clean:
        return ""
    said = spoken.strip()
    if not said:
        return clean
    pn = [_norm_tok(t) for t in said.split()]
    rn = [_norm_tok(t) for t in clean.split()]
    if rn and len(rn) < len(pn) and pn[: len(rn)] == rn:
        return ""
    if len(clean) < len(said) and said.lower().startswith(clean.lower()):
        return ""
    if " ".join(pn[-WORDS_TO_START_FROM:]).startswith(" ".join(rn)):
        return ""
    return strip_spoken_prefix(said, clean)


def strip_spoken_prefix(prefix: str, reply: str) -> str:
    text = reply.strip()
    if text in ("", "-", "—", "–"):
        return ""
    said = prefix.strip()
    if not said:
        return text
    p_toks = said.split()
    r_toks = text.split()
    pn = [_norm_tok(t) for t in p_toks]
    rn = [_norm_tok(t) for t in r_toks]
    if len(rn) >= len(pn) and pn and rn[: len(pn)] == pn:
        return " ".join(r_toks[len(pn) :]).strip()
    same = next((i for i, (a, b) in enumerate(zip(pn, rn)) if a != b), min(len(pn), len(rn)))
    if same >= MIN_WORDS_RESTARTED:
        return " ".join(r_toks[same:]).strip()
    max_k = min(len(pn), len(rn))
    for k in range(max_k, 0, -1):
        if pn[-k:] == rn[:k]:
            if k >= 2:
                return " ".join(r_toks[k:]).strip()
            word = pn[-1]
            if len(word) >= 3 and not (len(pn) >= 2 and word in _SINGLE_OVERLAP_STOPWORDS):
                return " ".join(r_toks[1:]).strip()
    for size in range(min(len(said), len(text)), MIN_CHAR_OVERLAP - 1, -1):
        if said.endswith(text[:size]):
            matched = text[:size]
            if len(pn) >= 2 and len(matched.split()) <= 1 and _norm_tok(matched) in _SINGLE_OVERLAP_STOPWORDS:
                continue
            return text[size:].strip()
    return text


LATE_REPLY_WAIT_SEC = 5.0
KEEP_TRYING_SEC = 10.0
LONGEST_PAUSE_SEC = 2.0
DEFAULT_FALLBACK_AFTER_SEC = 3.0
DEFAULT_BREAKER_FAILURES = 2
DEFAULT_BREAKER_PROBE_SEC = 5.0
DEFAULT_LOCAL_TIMEOUT_SEC = 10.0
STREAM_CHUNK_TIMEOUT_SEC = 0.6
STREAM_DRAIN_TIMEOUT_SEC = 0.05
CPU_BACKUP = {"device": "cpu", "quant": "cpu_q4"}
PASSING_STATUS = frozenset({408, 425, 429})
BREAKER_STATUS = frozenset({401, 402, 404, 408, 425, 429})


def may_pass(error: Exception) -> bool:
    import httpx

    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500 or error.response.status_code in PASSING_STATUS
    return isinstance(error, httpx.TransportError)


def trips_breaker(error: Exception) -> bool:
    import httpx

    if isinstance(error, EmptyReply):
        return False
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500 or error.response.status_code in BREAKER_STATUS
    return True


def next_provider_first(body: dict) -> dict:
    provider = body.get("provider") or {}
    order = provider.get("order") or []
    if len(order) < 2:
        return body
    return {**body, "provider": {**provider, "order": [*order[1:], order[0]]}}


class EmptyReply(Exception):
    pass


@translators.register("api")
class ApiTranslation(Translator):
    SETTINGS = {
        "url": ("url", str),
        "model": ("model", str),
        "key_env": ("key_env", str),
        "reasoning_effort": ("reasoning_effort", str),
        "context_turns": ("context_turns", int),
        "max_tokens": ("max_tokens", int),
        "timeout_sec": ("timeout_sec", float),
        "second_try_after_sec": ("second_try_after_sec", float),
        "keep_trying_sec": ("keep_trying_sec", float),
        "usage_path": ("usage_path", str),
        "extra_body": ("extra_body", dict),
        "fallback_model": ("fallback_model", str),
        "strip_punctuation": ("strip_punctuation", bool),
        "context_on_fragments": ("context_on_fragments", bool),
        "spoken_register": ("spoken_register", bool),
        "spontaneous_mode": ("spontaneous_mode", bool),
        "local_fallback": ("local_fallback", dict),
        "topic": ("topic", str),
        "glossary": ("glossary", list),
        "glossary_gate": ("glossary_gate", bool),
        "stream_drafts": ("stream_drafts", bool),
    }

    no_room_for: set[tuple] = set()

    @classmethod
    def needs(cls, settings: dict) -> list[needs.Missing]:
        missing = needs.env_key(
            settings.get("key_env", DEFAULT_KEY_ENV),
            f"The translator ({settings.get('model')} at {settings.get('url', DEFAULT_URL)})",
        )
        fallback = settings.get("local_fallback")
        if not fallback:
            return missing
        from .local import LocalTranslation

        wanted = [fallback, *([{**fallback, **CPU_BACKUP}] if fallback.get("cpu_backup") else [])]
        found = [LocalTranslation.needs(opts) for opts in wanted if opts.get("model")]
        if missing and all(any(m.level == needs.Level.STOP for m in each) for each in found):
            return missing + [m for each in found for m in each]
        return needs.only_warn(missing, "Everything would be translated on this computer.") + needs.only_warn(
            [m for each in found for m in each],
            "Lines would stay untranslated whenever the paid translator is slow or down.",
        )

    async def load(self) -> None:
        import httpx

        self.url = self.settings.get("url", DEFAULT_URL).rstrip("/")
        self.model = self.settings.get("model")
        if not self.model:
            raise ConfigError("translation.api needs a model")
        key_env = self.settings.get("key_env", DEFAULT_KEY_ENV)
        key = os.environ.get(key_env, "").strip()
        if not key and not self.settings.get("local_fallback"):
            raise ConfigError(f"translation.api needs {key_env} in the environment")
        self.only_local = not key
        self.reasoning_effort = self.settings.get("reasoning_effort", "low")
        self.context_turns = self.settings.get("context_turns", 1)
        self.max_tokens = self.settings.get("max_tokens", 1024)
        self.extra_body = self.settings.get("extra_body", {})
        self.fallback_model = self.settings.get("fallback_model", self.model)
        self.strip_punctuation = self.settings.get("strip_punctuation", False)
        self.context_on_fragments = self.settings.get("context_on_fragments", False)
        self.spoken_register = self.settings.get("spoken_register", False)
        self.spontaneous_mode = bool(self.settings.get("spontaneous_mode", False))
        self.topic = (self.settings.get("topic") or "").strip()
        self.glossary = [str(t).strip() for t in (self.settings.get("glossary") or ()) if str(t).strip()]
        self.glossary_gate = bool(self.settings.get("glossary_gate", False))
        self.stream_drafts = bool(self.settings.get("stream_drafts", False))
        self.usage_path = Path(self.settings.get("usage_path", DEFAULT_USAGE_PATH))
        self.calls = 0
        self.failed = 0
        self.fallback_calls = 0
        self.cache_hits = 0
        self.cost_usd = 0.0
        self._replay_cache = ExactTranslationCache.from_env()
        self._init_fallback(self.settings.get("local_fallback"))
        if self._fallback_cfg is not None and (self.only_local or self._fallback_cfg.get("preload", True)):
            await self._ensure_local()
        if self.only_local:
            if self._local is None:
                raise ConfigError(f"without {key_env} a local translator is needed, and none could be loaded")
            log.info("[LOAD] no %s: everything is translated on this computer", key_env)
            return
        self.client = httpx.AsyncClient(
            timeout=self.settings.get("timeout_sec", 20.0),
            limits=httpx.Limits(keepalive_expiry=60.0),
            headers={"Authorization": f"Bearer {key}"})
        log.info("[LOAD] api translation %s at %s", self.model, self.url)

    def __init__(self, settings: dict, *, cfg):
        super().__init__(settings, cfg=cfg)
        self._requests: set[asyncio.Task] = set()
        self.only_local = False
        self.client = None
        self.model = settings.get("model", "")
        self.reasoning_effort = settings.get("reasoning_effort", "low")
        self.context_turns = settings.get("context_turns", 1)
        self.max_tokens = settings.get("max_tokens", 1024)
        self.extra_body = settings.get("extra_body", {})
        self.strip_punctuation = settings.get("strip_punctuation", False)
        self.context_on_fragments = settings.get("context_on_fragments", False)
        self.spoken_register = settings.get("spoken_register", False)
        self.spontaneous_mode = bool(settings.get("spontaneous_mode", False))
        self.fallback_calls = 0
        self.cache_hits = 0
        self.failed = 0
        self.topic = (settings.get("topic") or "").strip()
        self.glossary = [str(t).strip() for t in (settings.get("glossary") or ()) if str(t).strip()]
        self.glossary_gate = bool(settings.get("glossary_gate", False))
        self.stream_drafts = bool(settings.get("stream_drafts", False))
        self._room_topic: str | None = None
        self._room_glossary: list[str] | None = None
        self._replay_cache = ExactTranslationCache.from_env()
        self._init_fallback(settings.get("local_fallback"))

    def start(self, *, topic: str | None = None, glossary: list[str] | tuple[str, ...] | None = None, **_) -> None:
        self._room_topic = None if topic is None else topic.strip()
        self._room_glossary = (
            None
            if glossary is None
            else [str(t).strip() for t in glossary if str(t).strip()]
        )
        if self._local is not None:
            self._local.start(topic=self._room_topic, glossary=self._room_glossary)

    def set_context(
        self,
        *,
        topic: str | None = None,
        glossary: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        if topic is not None:
            self._room_topic = topic.strip()
        if glossary is not None:
            self._room_glossary = [str(t).strip() for t in glossary if str(t).strip()]
        if self._local is not None:
            self._local.set_context(topic=topic, glossary=glossary)

    def _init_fallback(self, cfg: dict | None) -> None:
        self._fallback_cfg = dict(cfg) if cfg else None
        self._fallback_disabled = False
        self._local = None
        self._local_lock = None
        self._consecutive_failures = 0
        self._breaker_open = False
        self._next_probe_at = 0.0
        self._probe_task: asyncio.Task | None = None
        self._breaker_event: asyncio.Event | None = None
        self._fallback_after_sec = float((cfg or {}).get("fallback_after_sec", DEFAULT_FALLBACK_AFTER_SEC))
        self._breaker_failures = max(1, int((cfg or {}).get("breaker_failures", DEFAULT_BREAKER_FAILURES)))
        self._breaker_probe_sec = float((cfg or {}).get("breaker_probe_sec", DEFAULT_BREAKER_PROBE_SEC))
        self._local_timeout_sec = float((cfg or {}).get("local_timeout_sec", DEFAULT_LOCAL_TIMEOUT_SEC))

    @property
    def degraded(self) -> bool:
        return self._fallback_cfg is not None and not self._fallback_disabled and self._breaker_open

    def _event(self) -> asyncio.Event:
        if self._breaker_event is None:
            self._breaker_event = asyncio.Event()
            if self._breaker_open:
                self._breaker_event.set()
        return self._breaker_event

    def _record_api_success(self) -> None:
        was_open = self._breaker_open
        self._consecutive_failures = 0
        self._breaker_open = False
        if self._breaker_event is not None:
            self._breaker_event.clear()
        if was_open:
            log.info("[TRANS-BREAKER] closed; cloud API recovered")

    def _record_api_failure(self, reason: str = "") -> None:
        if self._fallback_cfg is None:
            return
        self._consecutive_failures += 1
        if not self._breaker_open and self._consecutive_failures >= self._breaker_failures:
            self._breaker_open = True
            self._next_probe_at = time.monotonic() + self._breaker_probe_sec
            if self._breaker_event is not None:
                self._breaker_event.set()
            log.warning("[TRANS-BREAKER] opened after %d failures (%s)", self._consecutive_failures, reason)

    async def _ensure_local(self):
        if self._local is not None:
            return self._local
        if self._fallback_cfg is None or self._fallback_disabled:
            return None
        if self._local_lock is None:
            self._local_lock = asyncio.Lock()
        async with self._local_lock:
            if self._local is not None:
                return self._local
            if self._fallback_disabled:
                return None
            for opts in self._local_choices():
                if self._place(opts) in self.no_room_for:
                    continue
                self._local = await self._load_local(opts)
                if self._local is not None:
                    return self._local
            self._fallback_disabled = True
            self._breaker_open = False
            if self._breaker_event is not None:
                self._breaker_event.clear()
            log.warning("[TRANS-FALLBACK-OFF] no local fallback could be loaded")
        return None

    def _local_choices(self) -> list[dict]:
        cpu = self._fallback_cfg.get("cpu_backup")
        return [self._fallback_cfg, *([{**self._fallback_cfg, **CPU_BACKUP}] if cpu else [])]

    @staticmethod
    def _place(opts: dict) -> tuple:
        return opts.get("model"), opts.get("device"), opts.get("quant")

    async def _load_local(self, opts: dict):
        from .local import LocalTranslation

        local_opts = {k: v for k, v in opts.items() if k in LocalTranslation.SETTINGS}
        if "stream_drafts" not in local_opts and getattr(self, "stream_drafts", False):
            local_opts["stream_drafts"] = True
        if "topic" not in local_opts and getattr(self, "topic", ""):
            local_opts["topic"] = self.topic
        if "glossary" not in local_opts and getattr(self, "glossary", None):
            local_opts["glossary"] = list(self.glossary)
        try:
            local = LocalTranslation(
                LocalTranslation.validate(local_opts, kind="translation"), cfg=self.cfg
            )
            await local.load()
            if self._room_topic is not None or self._room_glossary is not None:
                local.start(topic=self._room_topic, glossary=self._room_glossary)
            return local
        except Exception as e:
            err_msg = str(e)
            if "out of memory" in err_msg:
                self.no_room_for.add(self._place(opts))
            traceback.clear_frames(e.__traceback__)
            local = None
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
            log.warning("[TRANS-FALLBACK-LOAD-ERROR] %s on %s: %s", opts.get("model"), opts.get("device"), err_msg)
            return None

    async def _translate_local(
        self,
        text: str,
        target_lang: str,
        source_lang: str | None,
        context: list[str],
        spoken: str,
        on_delta=None,
        raise_on_error: bool = False,
    ) -> tuple[str, str]:
        local = await self._ensure_local()
        if local is None:
            if raise_on_error:
                raise TranslationFailed("local fallback unavailable")
            return "", ""
        done = False
        try:
            call_kw: dict = {"context": context, "prefix": spoken}
            if on_delta is not None:
                call_kw["on_delta"] = lambda s: None if done else on_delta(s)
            if raise_on_error:
                import inspect as _inspect

                if "raise_on_error" in _inspect.signature(local.translate).parameters:
                    call_kw["raise_on_error"] = True
            out, lang = await asyncio.wait_for(
                local.translate(
                    text,
                    target_lang,
                    source_lang,
                    **call_kw,
                ),
                timeout=self._local_timeout_sec,
            )
        except Exception as e:
            log.warning("[TRANS-FALLBACK-ERROR] %s", e)
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            if raise_on_error:
                if isinstance(e, TranslationFailed):
                    raise
                raise TranslationFailed(str(e)) from e
            return "", ""
        finally:
            done = True
        cleaned = without_reasoning(out)
        if spoken:
            cleaned = strip_spoken_prefix(spoken, cleaned)
        if not cleaned:
            return "", ""
        self.fallback_calls += 1
        log.info("[TRANS-FALLBACK] %s -> %s (%d chars)", source_lang or lang, target_lang, len(cleaned))
        return cleaned, source_lang or lang or ""

    def _maybe_schedule_probe(self, prompt: list[dict], *, allow_empty: bool) -> None:
        now = time.monotonic()
        if now < self._next_probe_at:
            return
        if self._probe_task is not None and not self._probe_task.done():
            return
        self._next_probe_at = now + self._breaker_probe_sec

        async def probe() -> None:
            try:
                await asyncio.wait_for(
                    self._chat(prompt, self.model, allow_empty=allow_empty),
                    timeout=min(self._fallback_after_sec, 4.0),
                )
            except Exception:  # noqa: BLE001
                return
            self._record_api_success()

        self._probe_task = asyncio.create_task(probe())
        self._probe_task.add_done_callback(lambda t: t.cancelled() or t.exception())

    async def close(self) -> None:
        if self._probe_task is not None and not self._probe_task.done():
            self._probe_task.cancel()
        if self._requests:
            _, unanswered = await asyncio.wait(self._requests, timeout=LATE_REPLY_WAIT_SEC)
            if unanswered:
                log.warning("[USAGE-UNKNOWN] left %d calls to %s unanswered", len(unanswered), self.model)
        log.info(
            "[USAGE] calls=%d failed=%d fallback=%d cost_usd=%.4f",
            self.calls,
            self.failed,
            self.fallback_calls,
            self.cost_usd,
        )
        if self.client is None:
            return
        try:
            await self.client.aclose()
        except RuntimeError:
            pass

    async def translate(self, text: str, target_lang: str,
                        source_lang: str | None = None,
                        context: list[str] | None = None,
                        prefix: str = "",
                        on_delta=None,
                        raise_on_error: bool = False) -> tuple[str, str]:
        if not text.strip() or not target_lang:
            return "", ""
        if source_lang == target_lang:
            return text, source_lang
        spoken = prefix.strip()
        ctx = context or []
        if getattr(self, "only_local", False):
            return await self._translate_local(
                text.strip(), target_lang, source_lang, ctx, spoken,
                on_delta=on_delta, raise_on_error=raise_on_error,
            )
        prompt = self._prompt(text.strip(), target_lang, source_lang, ctx, prefix=spoken)
        use_stream = on_delta is not None and getattr(self, "stream_drafts", False)
        if use_stream:
            cloud_cb = (lambda s: on_delta(_strip_stream_prefix(spoken, s))) if spoken else on_delta
            has_fb = self._fallback_cfg is not None and not self._fallback_disabled
            if has_fb and self._breaker_open:
                self._maybe_schedule_probe(prompt, allow_empty=bool(spoken))
                out, lang = await self._translate_local(
                    text.strip(), target_lang, source_lang, ctx, spoken, on_delta=on_delta
                )
                if out:
                    return out, lang
            listening = True
            request = self._until_answered(
                self._chat_stream(
                    prompt,
                    self.model,
                    on_delta=lambda s: cloud_cb(s) if listening else None,
                    allow_empty=bool(spoken),
                    first_token_timeout=self._fallback_after_sec if has_fb else None,
                    chunk_timeout=STREAM_CHUNK_TIMEOUT_SEC if has_fb else None,
                    total_timeout=self.settings.get("timeout_sec", 20.0),
                )
            )
            try:
                reply = await asyncio.shield(request)
            except Exception as e:
                listening = False
                self.failed += 1
                if trips_breaker(e):
                    self._record_api_failure(type(e).__name__)
                log.warning("[TRANS-STREAM-ERROR] %s", e)
                if has_fb:
                    return await self._translate_local(
                        text.strip(), target_lang, source_lang, ctx, spoken,
                        on_delta=on_delta, raise_on_error=raise_on_error,
                    )
                if raise_on_error:
                    raise TranslationFailed(str(e)) from e
                return "", ""
            finally:
                listening = False
            self._record_api_success()
            cleaned = without_reasoning(reply)
            if spoken:
                return strip_spoken_prefix(spoken, cleaned), source_lang or ""
            return cleaned, source_lang or ""
        if self._fallback_cfg is None or self._fallback_disabled:
            try:
                reply = await (self._ask(prompt, allow_empty=True) if spoken else self._ask(prompt))
            except Exception as e:
                self.failed += 1
                log.warning("[TRANS-ERROR] %s", e)
                if raise_on_error:
                    raise TranslationFailed(str(e)) from e
                return "", ""
            cleaned = without_reasoning(reply)
            if spoken:
                return strip_spoken_prefix(spoken, cleaned), source_lang or ""
            return cleaned, source_lang or ""
        return await self._translate_with_fallback(
            text.strip(), target_lang, source_lang, ctx, spoken, prompt,
            raise_on_error=raise_on_error,
        )

    async def _translate_with_fallback(
        self,
        text: str,
        target_lang: str,
        source_lang: str | None,
        context: list[str],
        spoken: str,
        prompt: list[dict],
        raise_on_error: bool = False,
    ) -> tuple[str, str]:
        if self._breaker_open:
            self._maybe_schedule_probe(prompt, allow_empty=bool(spoken))
            out, lang = await self._translate_local(text, target_lang, source_lang, context, spoken)
            if out:
                return out, lang
        started = time.monotonic()
        api_task = asyncio.create_task(self._ask(prompt, allow_empty=bool(spoken)))
        self._requests.add(api_task)
        api_task.add_done_callback(self._requests.discard)
        api_task.add_done_callback(lambda t: t.cancelled() or t.exception())
        breaker_wait = asyncio.create_task(self._event().wait())
        try:
            done, _ = await asyncio.wait(
                {api_task, breaker_wait},
                timeout=self._fallback_after_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            breaker_wait.cancel()
            if time.monotonic() - started >= self._fallback_after_sec:
                self._record_api_failure("cancelled_slow")
            raise
        finally:
            if not breaker_wait.done():
                breaker_wait.cancel()
        if api_task in done:
            try:
                reply = api_task.result()
            except Exception as e:  # noqa: BLE001
                self.failed += 1
                if trips_breaker(e):
                    self._record_api_failure(type(e).__name__)
                log.warning("[TRANS-ERROR] %s; using local fallback", e)
                return await self._translate_local(
                    text, target_lang, source_lang, context, spoken, raise_on_error=raise_on_error
                )
            self._record_api_success()
            cleaned = without_reasoning(reply)
            if spoken:
                return strip_spoken_prefix(spoken, cleaned), source_lang or ""
            return cleaned, source_lang or ""
        local_task = asyncio.create_task(
            self._translate_local(text, target_lang, source_lang, context, spoken)
        )
        local_task.add_done_callback(lambda t: t.cancelled() or t.exception())
        api_failed = False
        api_exc: BaseException | None = None
        local_empty = False
        try:
            while True:
                pending = {t for t in (api_task, local_task) if not t.done()}
                if not pending:
                    break
                finished, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                if api_task in finished:
                    try:
                        reply = api_task.result()
                    except Exception as e:  # noqa: BLE001
                        api_failed = True
                        api_exc = e
                        self.failed += 1
                        if trips_breaker(e):
                            self._record_api_failure(type(e).__name__)
                        if local_task.done():
                            res = local_task.result()
                            if not res[0] and raise_on_error:
                                raise TranslationFailed(str(e)) from e
                            return res
                        continue
                    if not local_task.done():
                        local_task.cancel()
                    self._record_api_success()
                    cleaned = without_reasoning(reply)
                    if spoken:
                        return strip_spoken_prefix(spoken, cleaned), source_lang or ""
                    return cleaned, source_lang or ""
                if local_task in finished:
                    res = local_task.result()
                    if not res[0] and not api_task.done():
                        local_empty = True
                        continue
                    if not api_failed:
                        self._record_api_failure("timeout_race")
                    if not res[0] and api_failed and raise_on_error:
                        raise TranslationFailed(str(api_exc)) from api_exc
                    return res
        except asyncio.CancelledError:
            local_task.cancel()
            if not api_failed:
                self._record_api_failure("cancelled_race")
            raise
        if local_empty:
            if api_failed and raise_on_error:
                raise TranslationFailed(str(api_exc)) from api_exc
            return "", ""
        return await local_task

    def _system_prompt(self, base: str) -> str:
        notes = [SPEECH_NOTE]
        if self.strip_punctuation:
            notes.append(NO_PUNCTUATION_NOTE)
        if getattr(self, "spoken_register", False):
            notes.append(SPOKEN_REGISTER_NOTE)
        if getattr(self, "spontaneous_mode", False):
            from core.pipeline.spoken_ledger import SPONTANEOUS_MT_NOTE

            notes.append(SPONTANEOUS_MT_NOTE)
        return " ".join([base, *notes])

    def _for_model(self, text: str) -> str:
        if not self.strip_punctuation:
            return text
        return " ".join(PUNCTUATION.sub(" ", text).split())

    def _prompt(self, text: str, target_lang: str, source_lang: str | None,
                context: list[str], *, prefix: str = "") -> list[dict]:
        source, target = language_name(source_lang), language_name(target_lang)
        earlier_turns = self._turns_to_show(text, context)
        text = self._for_model(text)
        parts: list[str] = []
        active_topic = self._room_topic if getattr(self, "_room_topic", None) is not None else getattr(self, "topic", "")
        active_glossary = (
            self._room_glossary
            if getattr(self, "_room_glossary", None) is not None
            else getattr(self, "glossary", [])
        )
        if active_topic:
            parts.append(f"Conversation topic: {active_topic}")
        if active_glossary and getattr(self, "glossary_gate", False):
            from .glossary_gate import select_glossary_terms

            active_glossary = list(select_glossary_terms(text, active_glossary, top_k=2))
        if active_glossary:
            parts.append(
                "Preferred terms and names (use these spellings when phonetically similar): "
                + ", ".join(active_glossary)
            )
        if earlier_turns:
            listed = "\n".join(f"- {self._for_model(turn)}" for turn in earlier_turns)
            parts.append(
                f"Earlier turns of the conversation, oldest first (context only; do NOT "
                f"translate these):\n{listed}"
            )
        if earlier_turns:
            parts.append(f"Translate ONLY the line below, which is in {source}, into {target}.\n\n{text}")
        else:
            parts.append(f"Translate the following {source} sentence into {target}.\n\n{text}")
        if prefix:
            last = " ".join(prefix.split()[-WORDS_TO_START_FROM:])
            parts.append(STARTED_NOTE.format(spoken=prefix, last=last))
        return [{"role": "system", "content": self._system_prompt(SYSTEM_PROMPT)},
                {"role": "user", "content": "\n\n".join(parts)}]

    def _turns_to_show(self, text: str, context: list[str]) -> list[str]:
        if not self.context_turns:
            return []
        if not getattr(self, "context_on_fragments", False) and not ends_a_sentence(text):
            return []
        return context[-self.context_turns:]

    def _cache_key(self, messages: list[dict], model: str, *, allow_empty: bool) -> str:
        return cache_key(
            model=model,
            messages=messages,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            extra_body=self.extra_body,
            allow_empty=allow_empty,
        )

    async def _cache_get(self, messages: list[dict], model: str, *, allow_empty: bool) -> tuple[str, str | None]:
        if self._replay_cache is None or not model:
            return "", None
        try:
            ck = self._cache_key(messages, model, allow_empty=allow_empty)
            cached = await asyncio.to_thread(self._replay_cache.get, ck)
            return ck, cached
        except Exception as e:
            log.warning("[TRANS-CACHE] lookup skipped: %s", e)
            return "", None

    async def _cache_put(self, ck: str, reply: str, *, allow_empty: bool) -> None:
        if self._replay_cache is None or not ck:
            return
        try:
            await asyncio.to_thread(self._replay_cache.put, ck, reply, allow_empty=allow_empty)
        except Exception as e:
            log.warning("[TRANS-CACHE] store skipped: %s", e)

    async def _ask(self, messages: list[dict], *, allow_empty: bool = False) -> str:
        ck, cached = await self._cache_get(messages, self.model, allow_empty=allow_empty)
        if cached is not None:
            self.cache_hits += 1
            return cached
        try:
            reply = await self._first_reply(messages, allow_empty=allow_empty)
            await self._cache_put(ck, reply, allow_empty=allow_empty)
            return reply
        except Exception as e:
            log.warning("[TRANS-RETRY] %r, asking %s", e, self.fallback_model)
        give_up_at = time.monotonic() + self.settings.get("keep_trying_sec", KEEP_TRYING_SEC)
        pause, elsewhere = 0.5, True
        while True:
            await asyncio.sleep(pause)
            try:
                reply = await asyncio.shield(
                    self._request(messages, self.fallback_model, allow_empty, elsewhere)
                )
                if self.fallback_model == self.model:
                    await self._cache_put(ck, reply, allow_empty=allow_empty)
                return reply
            except Exception as e:
                if not may_pass(e) or time.monotonic() + pause > give_up_at:
                    raise
                log.warning("[TRANS-RETRY] %r, trying again", e)
            pause, elsewhere = min(2 * pause, LONGEST_PAUSE_SEC), not elsewhere

    def _request(
        self, messages: list[dict], model: str, allow_empty: bool, elsewhere: bool = False
    ) -> asyncio.Task:
        return self._until_answered(
            self._chat(messages, model, allow_empty=allow_empty, elsewhere=elsewhere)
        )

    def _until_answered(self, call: Coroutine) -> asyncio.Task:
        """Runs on when nobody waits any more, so that the cost is recorded and the connection kept."""
        task = asyncio.create_task(call)
        self._requests.add(task)
        task.add_done_callback(self._requests.discard)
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        return task

    async def _first_reply(self, messages: list[dict], *, allow_empty: bool) -> str:
        patience = self.settings.get("second_try_after_sec")
        if not patience:
            return await asyncio.shield(self._request(messages, self.model, allow_empty))
        waiting = {self._request(messages, self.model, allow_empty)}
        done, _ = await asyncio.wait(waiting, timeout=patience)
        if not done:
            log.info("[TRANS-SECOND-TRY] no reply after %.1fs", patience)
            waiting.add(self._request(messages, self.model, allow_empty, elsewhere=True))
        while waiting:
            done, waiting = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            answered = [t for t in done if not t.exception()]
            if answered:
                return answered[0].result()
        return done.pop().result()

    async def _chat_stream(
        self,
        messages: list[dict],
        model: str,
        *,
        on_delta,
        allow_empty: bool = False,
        first_token_timeout: float | None = None,
        chunk_timeout: float | None = None,
        total_timeout: float | None = None,
    ) -> str:
        ck, cached = await self._cache_get(messages, model, allow_empty=allow_empty)
        if cached is not None:
            self.cache_hits += 1
            clean = _clean_stream_partial(cached)
            if clean:
                try:
                    on_delta(clean)
                except Exception:
                    log.debug("[TRANS-STREAM] on_delta callback failed", exc_info=True)
            return cached
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            **self.extra_body,
            "stream": True,
        }
        if "usage" in self.extra_body and "stream_options" not in body:
            body["stream_options"] = {"include_usage": True}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        chunks: list[str] = []
        finish_reason: str | None = None
        usage_meta: dict = {}
        usage.book(self.usage_path).ensure_recordable()
        started = time.monotonic()
        saw_done = False

        def _next_timeout() -> float | None:
            if saw_done:
                return STREAM_DRAIN_TIMEOUT_SEC
            rem = None if total_timeout is None else max(0.001, total_timeout - (time.monotonic() - started))
            step = chunk_timeout if chunks else first_token_timeout
            if step is None:
                return rem
            return step if rem is None else min(step, rem)

        async with self.client.stream("POST", f"{self.url}/chat/completions", json=body) as response:
            response.raise_for_status()
            lines = aiter(response.aiter_lines())
            while True:
                wait = _next_timeout()
                try:
                    raw_line = await (asyncio.wait_for(anext(lines), wait) if wait is not None else anext(lines))
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    if saw_done:
                        break
                    raise
                if saw_done:
                    continue
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    saw_done = True
                    continue
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if event.get("error"):
                    raise RuntimeError(f"stream error from {model}: {event['error']}")
                if event.get("provider"):
                    usage_meta["provider"] = event["provider"]
                if event.get("usage"):
                    usage_meta["usage"] = event["usage"]
                if event.get("estimated_cost"):
                    usage_meta["estimated_cost"] = event["estimated_cost"]
                choices = event.get("choices") or ()
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                    if finish_reason == "error":
                        raise RuntimeError(f"stream terminated with error from {model}")
                delta_text = (choice.get("delta") or {}).get("content") or ""
                if not delta_text:
                    continue
                chunks.append(delta_text)
                clean = _clean_stream_partial("".join(chunks))
                if clean:
                    try:
                        on_delta(clean)
                    except Exception:
                        log.debug("[TRANS-STREAM] on_delta callback failed", exc_info=True)
        content = "".join(chunks)
        self._record_usage(usage_meta, model, finish_reason)
        if not allow_empty and not without_reasoning(content):
            raise EmptyReply(f"empty reply from {model} (finish_reason={finish_reason})")
        await self._cache_put(ck, content, allow_empty=allow_empty)
        return content

    async def _chat(self, messages: list[dict], model: str, *, allow_empty: bool = False, elsewhere: bool = False) -> str:
        body = {"model": model, "messages": messages, "max_tokens": self.max_tokens,
                **(next_provider_first(self.extra_body) if elsewhere else self.extra_body)}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        usage.book(self.usage_path).ensure_recordable()
        response = await self.client.post(f"{self.url}/chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        self._record_usage(data, model, choice.get("finish_reason"))
        content = choice["message"].get("content") or ""
        if not allow_empty and not without_reasoning(content):
            raise EmptyReply(f"empty reply from {model} (finish_reason={choice.get('finish_reason')})")
        return content

    def _record_usage(self, data: dict, model: str, finish_reason: str | None) -> None:
        self.calls += 1
        spent = data.get("usage") or {}
        cost = float((data.get("estimated_cost") or {}).get("amount") or spent.get("cost") or 0.0)
        self.cost_usd += cost
        line = {"t": time.time(), "model": model,
                "in": spent.get("prompt_tokens"), "out": spent.get("completion_tokens"),
                "cost": cost, "finish": finish_reason, "provider": data.get("provider")}
        usage.book(self.usage_path).record(line)
        if self.calls % USAGE_LOG_EVERY == 0:
            log.info("[USAGE] calls=%d cost_usd=%.4f", self.calls, self.cost_usd)
