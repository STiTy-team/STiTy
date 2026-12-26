import re

CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONGSEONG = ("", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ")
VOWEL_FOLD = {"ㅐ": "ㅔ", "ㅒ": "ㅖ", "ㅙ": "ㅔ", "ㅚ": "ㅔ", "ㅞ": "ㅔ", "ㅛ": "ㅗ", "ㅠ": "ㅜ"}
SINO_MAP = {"0": "영", "1": "일", "2": "이", "3": "삼", "4": "사", "5": "오", "6": "육", "7": "칠", "8": "팔", "9": "구"}
NON_ALNUM_RE = re.compile(r"[^\w\s]", re.UNICODE)
HAS_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")


def _fold_sino_digits(text: str) -> str:
    return "".join(SINO_MAP.get(ch, ch) for ch in text)


def hangul_to_jamo(text: str, *, fold_vowels: bool = True) -> str:
    out: list[str] = []
    for ch in _fold_sino_digits(text):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            cho = CHOSEONG[idx // 588]
            jung = JUNGSEONG[(idx % 588) // 28]
            jong = JONGSEONG[idx % 28]
            if fold_vowels:
                jung = VOWEL_FOLD.get(jung, jung)
            out.append(cho)
            out.append(jung)
            if jong:
                out.append(jong)
        elif ch.isalnum():
            out.append(ch.lower())
    return "".join(out)


def english_phonetic_key(text: str) -> str:
    s = NON_ALNUM_RE.sub("", (text or "").lower())
    s = s.replace(" ", "")
    if not s:
        return ""
    for src, dst in (
        ("ph", "f"), ("ck", "k"), ("qu", "kw"), ("wh", "w"), ("wr", "r"),
        ("kn", "n"), ("gn", "n"), ("tch", "c"), ("sh", "s"), ("ch", "c"),
        ("dg", "j"), ("gh", ""), ("tion", "sn"), ("sion", "sn"),
        ("z", "s"), ("v", "f"), ("x", "ks"), ("q", "k"), ("c", "k"),
    ):
        s = s.replace(src, dst)
    if len(s) > 2 and s.endswith("e"):
        s = s[:-1]
    out: list[str] = []
    for i, ch in enumerate(s):
        mapped = "a" if (i > 0 and ch in "aeiouy") else ch
        if not out or out[-1] != mapped:
            out.append(mapped)
    return "".join(out)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) > len(b):
        a, b = b, a
    prev = list(range(len(a) + 1))
    for j, cb in enumerate(b, 1):
        curr = [j] + [0] * len(a)
        for i, ca in enumerate(a, 1):
            curr[i] = min(prev[i] + 1, curr[i - 1] + 1, prev[i - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def _sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return 1.0 - _levenshtein(a, b) / max(len(a), len(b))


def _term_key(term: str) -> tuple[str, str]:
    clean = NON_ALNUM_RE.sub(" ", term or "").strip()
    if HAS_HANGUL_RE.search(clean):
        return "ko", hangul_to_jamo(clean)
    return "en", english_phonetic_key(clean)


def term_similarity(source_text: str, term: str) -> float:
    src_raw = "".join(NON_ALNUM_RE.sub("", (source_text or "").lower()).split())
    term_raw = "".join(NON_ALNUM_RE.sub("", (term or "").lower()).split())
    if not src_raw or not term_raw:
        return 0.0
    if term_raw in src_raw or _fold_sino_digits(term_raw) in _fold_sino_digits(src_raw):
        return 1.0

    src_tokens = [t for t in NON_ALNUM_RE.sub(" ", source_text or "").split() if t]
    term_tokens = [t for t in NON_ALNUM_RE.sub(" ", term or "").split() if t]
    kind, target_key = _term_key(term)
    if not target_key:
        return 0.0

    if kind == "ko":
        src_jamo = hangul_to_jamo(src_raw)
        n = len(target_key)
        if not src_jamo or n == 0:
            return 0.0
        best = 0.0
        win_sizes = sorted({max(1, n - 1), n, n + 1})
        for wlen in win_sizes:
            if wlen > len(src_jamo):
                continue
            for i in range(0, len(src_jamo) - wlen + 1):
                s = _sim(src_jamo[i : i + wlen], target_key)
                if s > best:
                    best = s
                    if best >= 0.99:
                        return 1.0
        return round(best, 4)

    n_tok = max(1, len(term_tokens))
    best = 0.0
    for span in sorted({max(1, n_tok - 1), n_tok, n_tok + 1}):
        if span > len(src_tokens):
            continue
        for i in range(0, len(src_tokens) - span + 1):
            cand = " ".join(src_tokens[i : i + span])
            cand_key = english_phonetic_key(cand)
            if cand_key:
                s = _sim(cand_key, target_key)
                if s > best:
                    best = s
                    if best >= 0.99:
                        return 1.0
    return round(best, 4)


def select_glossary_terms(
    source_text: str,
    glossary: list[str] | tuple[str, ...],
    *,
    top_k: int = 2,
    min_similarity: float = 0.72,
) -> tuple[str, ...]:
    if not source_text or not glossary or top_k <= 0:
        return ()
    scored: list[tuple[float, int, str]] = []
    seen: set[str] = set()
    for idx, raw in enumerate(glossary):
        term = " ".join((raw or "").split())
        if not term or term in seen:
            continue
        seen.add(term)
        hint_term = term.split("=", 1)[0].strip() if "=" in term else term
        sim = term_similarity(source_text, hint_term)
        if sim >= min_similarity:
            scored.append((sim, -idx, term))
    scored.sort(reverse=True)
    return tuple(term for _, _, term in scored[:top_k])
