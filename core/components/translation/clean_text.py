import asyncio
import json
import re
from dataclasses import dataclass

from core.utils import logging
from core.utils.langs import CODE_TO_NAME

from .api import ApiTranslation
from .number_check import check_numbers
from .spoken_form import NEGATION as KO_NEGATION

log = logging.getLogger(__name__)

ANSWER_WITHIN_SEC = 1.5
MIN_RATIO = 0.50
MAX_RATIO = 1.15
SUPPORTED_LANGS = frozenset({"en", "ko"})

EN_NEGATION = re.compile(
    r"\b(?:not|no|never|none|nothing|nobody|nowhere|neither|nor|cannot|can't|won't|wouldn't|"
    r"shouldn't|couldn't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't)\b",
    re.IGNORECASE,
)
DIGITS_RE = re.compile(r"\d+(?:[.,]\d+)?")
EN_TROUBLE_RE = re.compile(r"\b(?:uh|um|er|hmm|hm|you know|kind of|sort of)\b|\.\.\.|…|—", re.IGNORECASE)
KO_TROUBLE_RE = re.compile(r"(?:^|\s)(?:어|음|그|막|뭐)(?=\s|[.,]|$)")
REPEAT_WORD_RE = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE)
PERIOD_LOWER_RE = re.compile(r"\.\s+[a-z]")

CLEAN_PROMPT = (
    "You tidy one line of a live conversation. You are an editor, not a writer.\n"
    'Return JSON: {{"source": "...", "translation": "..."}}\n'
    "source: the heard line as a correct {source_language} sentence. Remove fillers, stutters and false starts. "
    "Keep the speaker's words and politeness.\n"
    "translation: the shown translation as one correct {target_language} sentence. Repair only what is broken "
    "(broken joins, fillers, stutters, punctuation). Never re-translate an already grammatical translation; "
    "keep the wording wherever it is already correct.\n"
    "Keep every number, name, negation, question, doubt and who does what.\n"
    "A word that seems misheard stays as it is. An unfinished line stays unfinished. Never add, explain or answer.\n"
    'If a field needs no change, return "same" for it.'
)


@dataclass(frozen=True)
class CleanResult:
    source: str
    translation: str
    source_changed: bool
    translation_changed: bool


def _has_negation(text: str, lang: str) -> bool:
    return bool(KO_NEGATION.search(text)) if lang == "ko" else bool(EN_NEGATION.search(text))


def _script_preserved(orig: str, cand: str, lang: str) -> bool:
    if lang == "ko":
        o_ko = sum(1 for c in orig if "\uac00" <= c <= "\ud7a3")
        c_ko = sum(1 for c in cand if "\uac00" <= c <= "\ud7a3")
        return o_ko == 0 or c_ko > 0
    if lang == "en":
        o_en = sum(1 for c in orig if c.isascii() and c.isalpha())
        c_en = sum(1 for c in cand if c.isascii() and c.isalpha())
        return o_en == 0 or c_en > 0
    return True


def is_safe_clean(orig: str, cand: str, lang: str) -> bool:
    orig = (orig or "").strip()
    cand = (cand or "").strip()
    if not orig or not cand or cand.lower() == "same" or cand == orig:
        return False
    if "\n" in cand or not any(c.isalnum() for c in cand):
        return False
    ratio = len(cand) / max(1, len(orig))
    if not (MIN_RATIO <= ratio <= MAX_RATIO):
        return False
    if ("?" in orig or "？" in orig) != ("?" in cand or "？" in cand):
        return False
    if _has_negation(orig, lang) != _has_negation(cand, lang):
        return False
    if sorted(DIGITS_RE.findall(orig)) != sorted(DIGITS_RE.findall(cand)):
        return False
    if not (check_numbers(orig, cand).ok and check_numbers(cand, orig).ok):
        return False
    if not _script_preserved(orig, cand, lang):
        return False
    if cand.count('"') % 2 == 1 and orig.count('"') % 2 == 0:
        return False
    return True


def needs_clean(
    heard: str,
    shown: str,
    *,
    had_early_pieces: bool = False,
    confidence: float | None = None,
    unclear: bool = False,
    sung: bool = False,
) -> bool:
    if unclear or sung or (not heard.strip() and not shown.strip()):
        return False
    if had_early_pieces:
        return True
    if confidence is not None and confidence < -0.20:
        return True
    if EN_TROUBLE_RE.search(shown) or KO_TROUBLE_RE.search(heard):
        return True
    if REPEAT_WORD_RE.search(shown) or REPEAT_WORD_RE.search(heard):
        return True
    if PERIOD_LOWER_RE.search(shown):
        return True
    if shown.count('"') % 2 == 1:
        return True
    return False


def parse_clean_reply(raw: str) -> tuple[str, str] | None:
    s = (raw or "").strip()
    if not s:
        return None
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict):
        return None
    return str(obj.get("source", "same")).strip(), str(obj.get("translation", "same")).strip()


class LineCleaner:
    """Background post-editor for closed live lines (GRAM-5/GRAM-6)."""

    def __init__(self, settings: dict):
        cloud_only = {k: v for k, v in settings.items() if k != "local_fallback"}
        cloud_only.setdefault("usage_path", "clean_text_usage.jsonl")
        self._api = ApiTranslation(cloud_only, cfg=None)

    async def load(self) -> None:
        await self._api.load()

    async def close(self) -> None:
        await self._api.close()

    async def clean(
        self,
        heard: str,
        shown: str,
        *,
        source_lang: str,
        target_lang: str,
        earlier_lines: list[str] | tuple[str, ...] = (),
        had_early_pieces: bool = False,
        confidence: float | None = None,
        unclear: bool = False,
        sung: bool = False,
    ) -> CleanResult | None:
        heard = (heard or "").strip()
        shown = (shown or "").strip()
        if source_lang not in SUPPORTED_LANGS and target_lang not in SUPPORTED_LANGS:
            return None
        if not needs_clean(
            heard,
            shown,
            had_early_pieces=had_early_pieces,
            confidence=confidence,
            unclear=unclear,
            sung=sung,
        ):
            return None
        sys_msg = CLEAN_PROMPT.format(
            source_language=CODE_TO_NAME.get(source_lang, source_lang),
            target_language=CODE_TO_NAME.get(target_lang, target_lang),
        )
        ctx = ""
        recent = [ln.strip() for ln in earlier_lines[-2:] if ln and ln.strip()]
        if recent:
            ctx = "Earlier lines (context only):\n" + "\n".join(f"- {ln}" for ln in recent) + "\n\n"
        user_msg = f"{ctx}Heard ({source_lang}): {heard}\nShown ({target_lang}): {shown}"
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            raw = await asyncio.wait_for(self._api._chat(messages, self._api.model), ANSWER_WITHIN_SEC)
        except TimeoutError:
            log.warning("[CLEAN-TEXT] timed out after %.1fs", ANSWER_WITHIN_SEC)
            return None
        except Exception as e:
            log.warning("[CLEAN-TEXT] kept original line: %r", e)
            return None
        parsed = parse_clean_reply(raw)
        if parsed is None:
            return None
        src_cand, tgt_cand = parsed
        src_ok = is_safe_clean(heard, src_cand, source_lang)
        tgt_ok = is_safe_clean(shown, tgt_cand, target_lang)
        if not src_ok and not tgt_ok:
            return None
        return CleanResult(
            source=src_cand if src_ok else heard,
            translation=tgt_cand if tgt_ok else shown,
            source_changed=src_ok,
            translation_changed=tgt_ok,
        )
