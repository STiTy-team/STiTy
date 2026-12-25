from core.components.registry import Transcribed
from core.utils import langs

from .quality_gate import QualityGate


class ConversationMemory:
    def __init__(self):
        self.said_so_far: list[str] = []
        self.turn_pairs: list[tuple[str, str]] = []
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
        self.turn_pairs = []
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
        self.turn_pairs.append((original, ""))
        if item.language:
            self.met_languages |= {item.language}

    def record_translation(self, original: str, translation: str) -> None:
        src = (original or "").strip()
        tgt = (translation or "").strip()
        if not src or not tgt or tgt == src:
            return
        for idx in range(len(self.turn_pairs) - 1, max(-1, len(self.turn_pairs) - 9), -1):
            pair_src, pair_tgt = self.turn_pairs[idx]
            if not pair_tgt and pair_src.strip() == src:
                self.turn_pairs[idx] = (pair_src, tgt)
                return

    def context_snapshot(self, *, with_translations: bool = False) -> list[str]:
        if not with_translations:
            return list(self.said_so_far)
        return [f"{s} => {t}" if (t and t != s) else s for s, t in self.turn_pairs]
