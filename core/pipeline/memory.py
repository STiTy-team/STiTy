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
        self.turn_meta: list[tuple[str, str]] = []
        self.home_languages = frozenset(
            langs.norm_code(code) for code in (*languages, target_lang, own_lang) if code
        )
        self.met_languages = self.home_languages

    def set_languages(self, languages: list[str], target_lang: str) -> None:
        home = frozenset(langs.norm_code(code) for code in (*languages, target_lang) if code)
        self.met_languages = (self.met_languages - self.home_languages) | home
        self.home_languages = home

    def remember(self, item: Transcribed, original: str, gate: QualityGate) -> None:
        if (
            not original
            or gate.is_doubtful(item.original, item.confidence, [])
            or gate.is_unproven(item, self.met_languages, self.home_languages)
        ):
            return
        self.said_so_far.append(original)
        self.turn_pairs.append((original, ""))
        if not hasattr(self, "turn_meta"):
            self.turn_meta = []
        spk = (getattr(item, "speaker", "") or "").strip()
        if spk.lower().startswith("speaker "):
            spk = f"S{spk.split()[-1]}"
        self.turn_meta.append((spk, (item.language or "").strip()))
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

    def context_snapshot(self, *, with_translations: bool = False, with_speakers: bool = False) -> list[str]:
        if not with_translations and not with_speakers:
            return list(self.said_so_far)
        meta = getattr(self, "turn_meta", [])
        out: list[str] = []
        for idx, (s, t) in enumerate(self.turn_pairs):
            body = f"{s} => {t}" if (with_translations and t and t != s) else s
            if with_speakers and idx < len(meta):
                spk, lang = meta[idx]
                if spk and lang:
                    body = f"[{spk} ({lang}): {body}]"
                elif spk:
                    body = f"[{spk}: {body}]"
                elif lang:
                    body = f"[({lang}): {body}]"
            out.append(body)
        return out
