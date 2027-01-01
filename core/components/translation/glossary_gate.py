import re

CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONGSEONG = ("", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ")
VOWEL_FOLD = {"ㅐ": "ㅔ", "ㅒ": "ㅖ", "ㅙ": "ㅔ", "ㅚ": "ㅔ", "ㅞ": "ㅔ", "ㅛ": "ㅗ", "ㅠ": "ㅜ"}
SINO_MAP = {"0": "영", "1": "일", "2": "이", "3": "삼", "4": "사", "5": "오", "6": "육", "7": "칠", "8": "팔", "9": "구"}
NON_ALNUM_RE = re.compile(r"[^\w\s]", re.UNICODE)
NUMBER_RE = re.compile(r"\d+")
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


def _edits(pattern: str, text: str, *, anywhere: bool = False) -> int:
    """Edits between two texts, or to the closest part of `text`. Myers 1999: one row per letter, as bits."""
    if not pattern or not text:
        return len(pattern) or (0 if anywhere else len(text))
    size = len(pattern)
    full, last = (1 << size) - 1, 1 << (size - 1)
    places: dict[str, int] = {}
    for i, ch in enumerate(pattern):
        places[ch] = places.get(ch, 0) | 1 << i
    more, less, edits = full, 0, size
    fewest = size
    for ch in text:
        hit = places.get(ch, 0)
        diagonal = (((hit & more) + more) ^ more) | hit | less
        up, down = less | ~(diagonal | more) & full, more & diagonal
        edits += bool(up & last) - bool(down & last)
        up = up << 1 | (not anywhere)
        more, less = (down << 1 | ~(diagonal | up)) & full, up & diagonal & full
        fewest = min(fewest, edits)
    return fewest if anywhere else edits


def _sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return 1.0 - _edits(a, b) / max(len(a), len(b))


def _term_key(term: str) -> tuple[str, str]:
    clean = NON_ALNUM_RE.sub(" ", term or "").strip()
    if HAS_HANGUL_RE.search(clean):
        return "ko", hangul_to_jamo(clean)
    return "en", english_phonetic_key(clean)


def numbers_conflict(source_text: str, term: str) -> bool:
    """A name with a number only fits where that number was heard: S24 is not S25."""
    wanted = [number.lstrip("0") for number in NUMBER_RE.findall(term)]
    heard = [number.lstrip("0") for number in NUMBER_RE.findall(source_text)]
    if not heard or all(number in heard for number in wanted):
        return False
    in_words = "".join(NON_ALNUM_RE.sub("", NUMBER_RE.sub("", source_text)).split())
    return _fold_sino_digits("".join(NON_ALNUM_RE.sub("", term).split())) not in in_words


def term_similarity(source_text: str, term: str, at_least: float = 0.0) -> float:
    """How well the term fits the closest part of the text; 0 where it can't reach `at_least`."""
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
        if 1.0 - _edits(target_key, src_jamo, anywhere=True) / (n + 1) < at_least:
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
            longer, shorter = max(len(cand_key), len(target_key)), min(len(cand_key), len(target_key))
            if cand_key and shorter / longer >= at_least:
                s = _sim(cand_key, target_key)
                if s > best:
                    best = s
                    if best >= 0.99:
                        return 1.0
    return round(best, 4)


def _effective_threshold(term: str, base: float) -> float:
    kind, key = _term_key(term)
    if kind == "ko":
        if len(key) <= 4:
            return max(base, 0.85)
        if len(key) <= 6:
            return max(base, 0.78)
        return base
    if len(key) <= 3:
        return max(base, 0.90)
    if len(key) <= 5:
        return max(base, 0.80)
    return base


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
        if numbers_conflict(source_text, hint_term):
            continue
        threshold = _effective_threshold(hint_term, min_similarity)
        sim = term_similarity(source_text, hint_term, threshold)
        if sim >= threshold:
            scored.append((sim, -idx, term))
    scored.sort(reverse=True)
    return tuple(term for _, _, term in scored[:top_k])
