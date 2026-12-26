"""Pure-Python meaning-relevant beam divergence classifier for M1 diagnostics and M8/M9 gating."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

NON_WORD = re.compile(r"[^\w]")
DIGIT_RE = re.compile(r"\d+")

FILLERS = {
    "um", "umm", "uh", "uhm", "er", "erm", "hmm", "mm", "mhm", "ah", "oh",
    "음", "어", "어어", "흠", "아", "그",
}

NEGATIONS_EN = {
    "no", "not", "never", "none", "nobody", "nothing", "neither", "nowhere",
    "without", "hardly", "dont", "didnt", "doesnt", "wont", "wouldnt", "cant",
    "cannot", "couldnt", "shouldnt", "isnt", "arent", "wasnt", "werent",
    "havent", "hasnt", "hadnt",
}

NEGATIONS_KO_SUBSTR = ("안", "못", "없", "아니", "않", "말고", "마세요")

KO_NUM_WORDS = {
    "영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구", "십", "백", "천", "만", "억",
    "하나", "한", "둘", "두", "셋", "세", "넷", "네", "다섯", "여섯", "일곱", "여덟", "아홉", "열",
}


def bare_word(token: str) -> str:
    return NON_WORD.sub("", token.lower())


def _is_number_token(raw: str, norm: str) -> bool:
    if DIGIT_RE.search(raw):
        return True
    if norm in KO_NUM_WORDS:
        return True
    return False


def _is_negation_token(norm: str) -> bool:
    if norm in NEGATIONS_EN:
        return True
    return any(norm.startswith(prefix) or norm == prefix for prefix in NEGATIONS_KO_SUBSTR)


def _is_proper_like(raw: str) -> bool:
    stripped = raw.strip(".,!?…~;:\"'“”‘’()[]—–-")
    return len(stripped) >= 2 and stripped[0].isupper() and stripped[1:].islower()


def _edit_ratio(a: list[str], b: list[str]) -> float:
    if not a and not b:
        return 0.0
    denom = max(len(a), len(b), 1)
    return round(1.0 - SequenceMatcher(None, a, b, autojunk=False).ratio(), 4)


def classify_beam_divergence(beam1_words: list[str], beam2_words: list[str], beam_diff: float | None = None) -> dict:
    if beam1_words == beam2_words:
        return {
            "kind": "identical",
            "edit_ratio": 0.0,
            "score": 0.0,
            "risk_tier": "low",
            "changed_pairs": [],
        }

    if not beam2_words:
        return {
            "kind": "missing_beam2",
            "edit_ratio": 0.0,
            "score": 0.0,
            "risk_tier": "unknown",
            "changed_pairs": [],
        }

    b1_bare = [bare_word(w) for w in beam1_words]
    b2_bare = [bare_word(w) for w in beam2_words]
    b1_clean = [w for w in b1_bare if w]
    b2_clean = [w for w in b2_bare if w]

    if b1_clean == b2_clean:
        return {
            "kind": "punct_case",
            "edit_ratio": 0.0,
            "score": 0.05,
            "risk_tier": "low",
            "changed_pairs": [],
        }

    matcher = SequenceMatcher(None, b1_bare, b2_bare, autojunk=False)
    changed_pairs = []
    has_neg = False
    has_num = False
    has_entity = False
    only_filler = True

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        seg1_raw = beam1_words[i1:i2]
        seg2_raw = beam2_words[j1:j2]
        seg1_norm = [w for w in b1_bare[i1:i2] if w]
        seg2_norm = [w for w in b2_bare[j1:j2] if w]
        changed_pairs.append((" ".join(seg1_raw), " ".join(seg2_raw)))

        for w in seg1_norm + seg2_norm:
            if w not in FILLERS:
                only_filler = False
            if _is_negation_token(w):
                has_neg = True
        for raw, norm in list(zip(seg1_raw, b1_bare[i1:i2])) + list(zip(seg2_raw, b2_bare[j1:j2])):
            if _is_number_token(raw, norm):
                has_num = True
            if _is_proper_like(raw):
                has_entity = True

    ratio = _edit_ratio(b1_clean, b2_clean)
    margin_factor = 1.0
    if beam_diff is not None:
        margin_factor = max(0.25, min(1.0, 1.0 - max(0.0, beam_diff) / 2.0))

    if has_neg:
        kind = "negation"
        base = min(1.0, 0.85 + 0.15 * ratio)
        tier = "high"
    elif has_num:
        kind = "number"
        base = min(1.0, 0.75 + 0.25 * ratio)
        tier = "high"
    elif has_entity:
        kind = "entity"
        base = min(1.0, 0.55 + 0.35 * ratio)
        tier = "high" if ratio >= 0.25 else "medium"
    elif only_filler:
        kind = "filler"
        base = 0.12
        tier = "low"
    else:
        kind = "lexical"
        base = min(1.0, 0.25 + 0.75 * ratio)
        tier = "high" if ratio >= 0.35 else "medium"

    score = round(base * margin_factor, 4)
    return {
        "kind": kind,
        "edit_ratio": ratio,
        "score": score,
        "risk_tier": tier,
        "changed_pairs": changed_pairs[:4],
    }


def summarize_divergence_records(records: list[dict]) -> dict:
    from collections import Counter

    counts = Counter()
    tiers = Counter()
    scores = []
    flicker_saved = 0
    high_risk_examples = []
    total = 0

    for rec in records:
        if rec.get("loop_restart"):
            continue
        b1 = [w["t"] if isinstance(w, dict) else w for w in (rec.get("beam1") or [])]
        b2 = rec.get("beam2") or []
        if not b1 and not b2:
            continue
        total += 1
        div = rec.get("divergence") or classify_beam_divergence(b1, b2, rec.get("beam_diff"))
        counts[div["kind"]] += 1
        tiers[div["risk_tier"]] += 1
        if div["risk_tier"] != "unknown":
            scores.append(div["score"])
        if div["kind"] in ("identical", "punct_case", "filler"):
            flicker_saved += 1
        if div["risk_tier"] == "high" and len(high_risk_examples) < 12:
            high_risk_examples.append({
                "scene": rec.get("scene"),
                "utt": rec.get("utt"),
                "t_scene": rec.get("t_scene"),
                "kind": div["kind"],
                "score": div["score"],
                "beam_diff": rec.get("beam_diff"),
                "changed": div["changed_pairs"],
            })

    mean_score = round(sum(scores) / len(scores), 4) if scores else 0.0
    return {
        "steps": total,
        "counts_by_kind": dict(counts.most_common()),
        "counts_by_tier": dict(tiers.most_common()),
        "mean_divergence_score": mean_score,
        "low_risk_share": round(flicker_saved / max(1, total), 4),
        "high_risk_examples": high_risk_examples,
    }
