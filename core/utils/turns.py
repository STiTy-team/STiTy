import re

HANGUL = re.compile(r"[가-힣]")
LATIN = re.compile(r"[A-Za-z]")
SENTENCE_END = re.compile(r"[.?!…]$")
CLAUSE_END = re.compile(r"[,;:]$")
MIN_WORDS_AT_CLAUSE_END = 3
MIN_WORDS_WITHOUT_PUNCTUATION = 5


def word_language(word: str) -> str:
    if HANGUL.search(word):
        return "ko"
    letters = re.sub(r"[^A-Za-z]", "", word)
    is_acronym = len(letters) > 1 and letters.isupper()
    return "en" if letters and not is_acronym else ""


def dominant(words: list[str]) -> str:
    spoken = [word_language(w) for w in words]
    korean, english = spoken.count("ko"), spoken.count("en")
    if not korean and not english:
        return ""
    return "ko" if korean > english else "en"


def run_before(languages: list[str], end: int) -> int:
    n = 0
    while n < end and languages[end - 1 - n] in (languages[end - 1], ""):
        n += 1
    return n


def run_after(languages: list[str], start: int) -> int:
    n = 0
    while start + n < len(languages) and languages[start + n] in (languages[start], ""):
        n += 1
    return n


def language_turns(words: list[str]) -> list[int]:
    languages = [word_language(w) for w in words]
    pieces, start = [], 0
    for i, word in enumerate(words, 1):
        switch = (
            i < len(words)
            and {languages[i - 1], languages[i]} == {"ko", "en"}
            and run_before(languages, i) >= MIN_WORDS_WITHOUT_PUNCTUATION
            and run_after(languages, i) >= MIN_WORDS_WITHOUT_PUNCTUATION
        )
        if i == len(words) or switch or SENTENCE_END.search(word) or CLAUSE_END.search(word):
            pieces.append((start, i))
            start = i
    cuts, turn_start = [], 0
    for (_, end), (_, next_end) in zip(pieces, pieces[1:]):
        before, after = words[turn_start:end], words[end:next_end]
        if {dominant(before), dominant(after)} != {"ko", "en"}:
            continue
        if CLAUSE_END.search(words[end - 1]) and min(len(before), len(after)) < MIN_WORDS_AT_CLAUSE_END:
            continue
        cuts.append(end)
        turn_start = end
    return cuts
