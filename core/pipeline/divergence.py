from dataclasses import dataclass
from difflib import SequenceMatcher
import math
import re

NON_WORD_RE = re.compile(r"[^\w]")
DIGIT_RE = re.compile(r"\d+")

FILLERS = frozenset({
    "um", "umm", "uh", "uhm", "er", "erm", "hmm", "mm", "mhm", "ah", "oh",
    "음", "어", "어어", "흠", "아", "그",
})
NEGATIONS_EN = frozenset({
    "no", "not", "never", "none", "nobody", "nothing", "neither", "nowhere",
    "without", "hardly", "dont", "didnt", "doesnt", "wont", "wouldnt", "cant",
    "cannot", "couldnt", "shouldnt", "isnt", "arent", "wasnt", "werent",
    "havent", "hasnt", "hadnt",
})
NEGATIONS_KO_PREFIXES = ("안", "못", "없", "아니", "않", "말고", "마세요")
KO_NUM_WORDS = frozenset({
    "영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구", "십", "백", "천", "만", "억",
    "하나", "한", "둘", "두", "셋", "세", "넷", "네", "다섯", "여섯", "일곱", "여덟", "아홉", "열",
})


@dataclass(frozen=True)
class BeamDivergence:
    kind: str
    score: float
    edit_ratio: float
    risk_tier: str
    action: str


def _bare(token: str) -> str:
    return NON_WORD_RE.sub("", (token or "").lower())


def _is_neg(norm: str) -> bool:
    return norm in NEGATIONS_EN or any(norm.startswith(p) for p in NEGATIONS_KO_PREFIXES)


def _is_num(raw: str, norm: str) -> bool:
    return bool(DIGIT_RE.search(raw)) or norm in KO_NUM_WORDS


def _is_entity(raw: str) -> bool:
    s = raw.strip(".,!?…~;:\"'“”‘’()[]—–-")
    return len(s) >= 2 and s[0].isupper() and s[1:].islower()


def classify_divergence(
    beam1_words: list[str],
    beam2_words: list[str],
    beam_diff: float | None = None,
    *,
    dual_threshold: float = 0.30,
    hold_threshold: float = 0.72,
) -> BeamDivergence:
    if beam1_words == beam2_words:
        return BeamDivergence("identical", 0.0, 0.0, "low", "commit_fast")
    if not beam2_words:
        return BeamDivergence("missing_beam2", 0.0, 0.0, "unknown", "commit_fast")
    b1_bare = [_bare(w) for w in beam1_words]
    b2_bare = [_bare(w) for w in beam2_words]
    b1_clean = [w for w in b1_bare if w]
    b2_clean = [w for w in b2_bare if w]
    if b1_clean == b2_clean:
        return BeamDivergence("punct_case", 0.05, 0.0, "low", "commit_fast")

    matcher = SequenceMatcher(None, b1_bare, b2_bare, autojunk=False)
    has_neg = False
    has_num = False
    has_entity = False
    only_filler = True
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        raws = beam1_words[i1:i2] + beam2_words[j1:j2]
        norms = b1_bare[i1:i2] + b2_bare[j1:j2]
        for raw, norm in zip(raws, norms):
            if not norm:
                continue
            if norm not in FILLERS:
                only_filler = False
            if _is_neg(norm):
                has_neg = True
            if _is_num(raw, norm):
                has_num = True
            if _is_entity(raw):
                has_entity = True

    ratio = round(1.0 - SequenceMatcher(None, b1_clean, b2_clean, autojunk=False).ratio(), 4)
    margin_factor = 1.0 if beam_diff is None else max(0.25, min(1.0, 1.0 - max(0.0, beam_diff) / 2.0))
    if has_neg:
        kind, base, tier = "negation", min(1.0, 0.85 + 0.15 * ratio), "high"
    elif has_num:
        kind, base, tier = "number", min(1.0, 0.75 + 0.25 * ratio), "high"
    elif has_entity:
        kind, base = "entity", min(1.0, 0.55 + 0.35 * ratio)
        tier = "high" if ratio >= 0.25 else "medium"
    elif only_filler:
        kind, base, tier = "filler", 0.12, "low"
    else:
        kind, base = "lexical", min(1.0, 0.25 + 0.75 * ratio)
        tier = "high" if ratio >= 0.35 else "medium"

    score = round(base * margin_factor, 4)
    if score >= hold_threshold:
        action = "hold"
    elif score >= dual_threshold:
        action = "dual_beam_mt"
    else:
        action = "commit_fast"
    return BeamDivergence(kind, score, ratio, tier, action)


def semantic_score_divergence(token_log_probs_a: list[float], token_log_probs_b: list[float], scale: float = 1.5) -> float:
    if not token_log_probs_a or not token_log_probs_b:
        return 0.0
    nll_a = -sum(token_log_probs_a) / len(token_log_probs_a)
    nll_b = -sum(token_log_probs_b) / len(token_log_probs_b)
    return round(math.tanh(abs(nll_a - nll_b) / max(0.1, scale)), 4)


def format_dual_beam_source(beam1_text: str, beam2_text: str) -> str:
    b1 = (beam1_text or "").strip()
    b2 = (beam2_text or "").strip()
    if not b2 or b1 == b2:
        return b1
    return f"{b1}\n(Alt ASR reading: {b2})"
