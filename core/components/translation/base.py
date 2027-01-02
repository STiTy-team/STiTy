from ..registry import Component


class TranslationFailed(RuntimeError):
    """Raised when a translation provider fails on a required (final) translation."""


class Translator(Component):
    async def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str | None = None,
        context: list[str] | None = None,
    ) -> tuple[str, str]:
        raise NotImplementedError
