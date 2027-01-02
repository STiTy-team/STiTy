import inspect

from core.utils import cache
from core.utils import logging

from .. import needs
from . import translators
from .base import TranslationFailed, Translator

log = logging.getLogger(__name__)

DEFAULT_MODEL = "google/madlad400-3b-mt"
DOWNLOAD_GB = {"tencent/Hy-MT2-1.8B": 4.1}


def _context_turns(value) -> int:
    turns = int(value)
    if turns < 0:
        raise ValueError(f"context_turns must not be negative, got {turns}")
    return turns


@translators.register("local")
class LocalTranslation(Translator):
    SETTINGS = {
        "model": ("model", str),
        "device": ("device", str),
        "quant": ("quant", str),
        "context_turns": ("context_turns", _context_turns),
        "max_new_tokens": ("max_new_tokens", int),
        "topic": ("topic", str),
        "glossary": ("glossary", list),
        "glossary_gate": ("glossary_gate", bool),
        "stream_drafts": ("stream_drafts", bool),
    }

    translator = None
    calls = 0
    failed = 0

    def __init__(self, settings: dict, *, cfg):
        super().__init__(settings, cfg=cfg)
        self.topic = (settings.get("topic") or "").strip()
        self.glossary = [str(t).strip() for t in (settings.get("glossary") or ()) if str(t).strip()]
        self.glossary_gate = bool(settings.get("glossary_gate", False))
        self.stream_drafts = bool(settings.get("stream_drafts", False))
        self._room_topic: str | None = None
        self._room_glossary: list[str] | None = None

    def start(
        self,
        *,
        topic: str | None = None,
        glossary: list[str] | tuple[str, ...] | None = None,
        **_,
    ) -> None:
        self._room_topic = None if topic is None else topic.strip()
        self._room_glossary = (
            None
            if glossary is None
            else [str(t).strip() for t in glossary if str(t).strip()]
        )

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

    @classmethod
    def needs(cls, settings: dict) -> list[needs.Missing]:
        name = "The local translator"
        model = settings.get("model", DEFAULT_MODEL)
        missing = needs.package("transformers", name) + needs.hub_model(model, name, DOWNLOAD_GB.get(model))
        if settings.get("quant") in ("4bit", "8bit"):
            missing += needs.package("bitsandbytes", name)
        if settings.get("quant") == "cpu_q4":
            from core.translator.cpu_hymt import GGUF_FILES, find_program

            if find_program() is None:
                missing += needs.program("llama-server", "The CPU translator", "install ollama or llama.cpp")
            if model in GGUF_FILES:
                missing += needs.hub_file(*GGUF_FILES[model], "The CPU translator", 1.1)
        if (settings.get("device") or "").startswith("cuda"):
            missing += needs.gpu(name)
        return missing

    async def load(self) -> None:
        self.model = self.settings.get("model", DEFAULT_MODEL)
        self.device = self.settings.get("device")
        self.quant = self.settings.get("quant")
        self.context_turns = self.settings.get("context_turns")
        self.max_new_tokens = self.settings.get("max_new_tokens")
        self.topic = (self.settings.get("topic") or "").strip()
        self.glossary = [str(t).strip() for t in (self.settings.get("glossary") or ()) if str(t).strip()]
        self.glossary_gate = bool(self.settings.get("glossary_gate", False))
        self.stream_drafts = bool(self.settings.get("stream_drafts", False))
        cache_key = ("local-translator", self.model, self.device, self.quant, self.context_turns, self.max_new_tokens)
        log.info("[LOAD] translation model %s", self.model)
        self.translator = await cache.load(cache_key, self._build_translator)

    async def _build_translator(self):
        from core.translator.local_translator import make_translator

        extra = {} if self.quant is None else {"quant": self.quant}
        if self.context_turns is not None:
            extra["context_window"] = self.context_turns
        if self.max_new_tokens is not None:
            extra["max_new_tokens"] = self.max_new_tokens
        translator = make_translator(model_name=self.model, device=self.device, **extra)
        translator.load()
        return translator

    async def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str | None = None,
        context: list[str] | None = None,
        prefix: str = "",
        on_delta=None,
        raise_on_error: bool = False,
    ) -> tuple[str, str]:
        if not text.strip() or not target_lang:
            return "", ""
        self.calls += 1
        active_topic = self._room_topic if self._room_topic is not None else self.topic
        active_glossary = self._room_glossary if self._room_glossary is not None else self.glossary
        if active_glossary and self.glossary_gate:
            from .glossary_gate import select_glossary_terms

            active_glossary = list(select_glossary_terms(text, active_glossary, top_k=2))
        try:
            params = inspect.signature(self.translator.translate).parameters
            kw: dict = {"context": context}
            if prefix and "prefix" in params:
                kw["prefix"] = prefix
            if active_topic and "topic" in params:
                kw["topic"] = active_topic
            if active_glossary and "glossary" in params:
                kw["glossary"] = active_glossary
            if on_delta is not None and self.stream_drafts and "on_delta" in params:
                kw["on_delta"] = on_delta
            return await self.translator.translate(text, target_lang, source_lang, **kw)
        except Exception as e:
            self.failed += 1
            log.warning("[TRANS-ERROR] %s", e)
            if raise_on_error:
                raise TranslationFailed(str(e)) from e
            return "", ""
