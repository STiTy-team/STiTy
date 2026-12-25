import inspect

from core.utils import cache
from core.utils import logging

from . import translators
from .base import Translator

log = logging.getLogger(__name__)

DEFAULT_MODEL = "google/madlad400-3b-mt"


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
    }

    translator = None
    calls = 0
    failed = 0

    async def load(self) -> None:
        self.model = self.settings.get("model", DEFAULT_MODEL)
        self.device = self.settings.get("device")
        self.quant = self.settings.get("quant")
        self.context_turns = self.settings.get("context_turns")
        self.max_new_tokens = self.settings.get("max_new_tokens")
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
    ) -> tuple[str, str]:
        if not text.strip() or not target_lang:
            return "", ""
        self.calls += 1
        try:
            accepts_prefix = "prefix" in inspect.signature(self.translator.translate).parameters
            if prefix and accepts_prefix:
                return await self.translator.translate(
                    text, target_lang, source_lang, context=context, prefix=prefix
                )
            return await self.translator.translate(text, target_lang, source_lang, context=context)
        except Exception as e:  # noqa: BLE001
            self.failed += 1
            log.warning("[TRANS-ERROR] %s", e)
            return "", ""
