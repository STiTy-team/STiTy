from core.components.registry import Transcribed
from core.utils import langs

from .quality_gate import QualityGate


class ConversationMemory:
    def __init__(self):
        self.said_so_far: list[str] = []
        self.home_languages: frozenset[str] = frozenset()
        self.met_languages: frozenset[str] = frozenset()

    def reset(
        self,
        *,
        languages: list[str],
        target_lang: str,
        own_lang: str | None = None,
    ) -> None:
        self.said_so_far = []
        self.home_languages = frozenset(
            langs.norm_code(code) for code in (*languages, target_lang, own_lang) if code
        )
        self.met_languages = self.home_languages

    def remember(self, item: Transcribed, original: str, gate: QualityGate) -> None:
        if (
            not original
            or gate.is_doubtful(item.original, item.confidence, [])
            or gate.is_unproven(item, self.met_languages, self.home_languages)
        ):
            return
        self.said_so_far.append(original)
        if item.language:
            self.met_languages |= {item.language}

    def context_snapshot(self) -> list[str]:
        return list(self.said_so_far)
