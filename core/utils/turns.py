import re
from collections import Counter

LETTERS = {
    "ko": re.compile(r"[가-힣]"),
    "ja": re.compile(r"[\u3040-\u30ff]"),
    "zh": re.compile(r"[\u4e00-\u9fff]"),
    "ar": re.compile(r"[\u0600-\u06ff]"),
    "el": re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]"),
}
LATIN = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]")
LATIN_LANGUAGES = frozenset({"de", "en", "es", "fr", "it", "nl", "pl", "pt", "vi"})
FULL_STOP = r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)\."
SENTENCE_END = re.compile(rf"(?:{FULL_STOP}|[?!…。？！])$")
CLAUSE_END = re.compile(r"[,;:、，]$")
UNSPACED = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
UNSPACED_CLAUSE = re.compile(r"(?<=[。？！，、])(?![。？！，、」』”’])|(?<=[.?!,])(?=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff])")
NEEDLESS_SPACE = re.compile(
    r"(?<=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff])\s+(?=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff,.?!、，。？！])"
    r"|(?<=[、，。？！])\s+(?=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff])"
    r"|(?<=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff][,.?!])\s+(?=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff])"
)
KOREAN_CONNECTIVE = re.compile(r"(?:[는은인한던]데|니까|지만|거든요?|[아어해]서|다가)$")
KOREAN_CLAUSE_OPENERS = frozenset({"그래서", "그러니까", "그니까", "근데", "그런데", "하지만", "그렇지만", "그리고", "그러면서"})
KOREAN_SENTENCE_ENDING = re.compile(r"(?:[았었했겠였]어|거야|이야|잖아|[았었했겠였]다|습니다|[아어여해세네예]요|죠)$")
MIN_WORDS_AT_CLAUSE_END = 3
MIN_WORDS_WITHOUT_PUNCTUATION = 5


def joins_korean_clauses(before: str, after: str) -> bool:
    if before in KOREAN_CLAUSE_OPENERS:
        return False
    return after in KOREAN_CLAUSE_OPENERS or bool(KOREAN_CONNECTIVE.search(before))


def ends_korean_sentence(before: str, after: str) -> bool:
    return after in KOREAN_CLAUSE_OPENERS and bool(KOREAN_SENTENCE_ENDING.search(before))


def clauses_in(word: str) -> list[str]:
    return [part for part in UNSPACED_CLAUSE.split(word) if part] if UNSPACED.search(word) else [word]


def without_needless_spaces(text: str) -> str:
    return NEEDLESS_SPACE.sub("", text)


def word_count(text: str) -> float:
    unspaced = len(UNSPACED.findall(text))
    if not unspaced:
        return len(text.split())
    return unspaced / 2 + sum(any(c.isalnum() for c in word) for word in UNSPACED.sub(" ", text).split())


def word_language(word: str, heard: str = "en") -> str:
    for lang, letters in LETTERS.items():
        if letters.search(word):
            return "ja" if lang == "zh" and LETTERS["ja"].search(word) else lang
    letters = "".join(LATIN.findall(word))
    is_acronym = len(letters) > 1 and letters.isupper()
    if not letters or is_acronym:
        return ""
    return heard if heard in LATIN_LANGUAGES else "latin"


def dominant(languages: list[str]) -> str:
    counts = Counter(lang for lang in languages if lang)
    if not counts:
        return ""
    return max(counts, key=lambda lang: (counts[lang], lang not in LETTERS))


def spoken_language(words: list[str], heard: list[str]) -> str:
    lang = dominant([word_language(w, h) for w, h in zip(words, heard)])
    return "" if lang == "latin" else lang


def has_foreign_words(text: str, target: str) -> bool:
    return target in LATIN_LANGUAGES and any(word_language(word) in LETTERS for word in text.split())


def script(lang: str) -> str:
    return lang if lang in LETTERS or not lang else "latin"


def run_of_script(languages: list[str]) -> int:
    n = 0
    while n < len(languages) and script(languages[n]) in (script(languages[0]), ""):
        n += 1
    return n


def language_turns(words: list[str], heard: list[str] | None = None) -> list[int]:
    languages = [word_language(w, h) for w, h in zip(words, heard or ["en"] * len(words))]
    pieces, start = [], 0
    for i, word in enumerate(words, 1):
        switch = (
            i < len(words)
            and languages[i - 1]
            and languages[i]
            and script(languages[i - 1]) != script(languages[i])
            and run_of_script(languages[i - 1 :: -1]) >= MIN_WORDS_WITHOUT_PUNCTUATION
            and run_of_script(languages[i:]) >= MIN_WORDS_WITHOUT_PUNCTUATION
        )
        if i == len(words) or switch or SENTENCE_END.search(word) or CLAUSE_END.search(word):
            pieces.append((start, i))
            start = i
    cuts, turn_start = [], 0
    for (_, end), (_, next_end) in zip(pieces, pieces[1:]):
        before, after = dominant(languages[turn_start:end]), dominant(languages[end:next_end])
        if not before or not after or before == after:
            continue
        if not SENTENCE_END.search(words[end - 1]):
            if script(before) == script(after):
                continue
            if CLAUSE_END.search(words[end - 1]) and min(end - turn_start, next_end - end) < MIN_WORDS_AT_CLAUSE_END:
                continue
        cuts.append(end)
        turn_start = end
    return cuts
