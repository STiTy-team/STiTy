import re
from dataclasses import dataclass

FIRST_WIDTH = 48
NEXT_WIDTH = 90
SHORTEST = 14
SLACK = 1.25

SENTENCE_END = ".!?…。？！"
CLAUSE_END = ",;:、，；："
UNSPACED_END = "。？！、，；："
CLOSERS = "\"')]}”’」』"
PAUSE_SEC = {"sentence": 0.25, "clause": 0.12, "word": 0.0}

_GAP_RE = re.compile(rf"\s+|(?<=[{UNSPACED_END}])(?=[^\s{UNSPACED_END}{re.escape(CLOSERS)}])")
_VOWEL_RE = re.compile(r"[aeiouy]", re.IGNORECASE)


@dataclass(frozen=True)
class Clause:
    text: str
    tail_sec: float

    @property
    def spoken(self) -> str:
        return " ".join(self.text.split())


def text_width(text: str) -> int:
    return sum(2 if ord(ch) >= 0x1100 else 1 for ch in " ".join(text.split()))


def _is_abbreviation(word: str, following: str) -> bool:
    if not word.isascii() or word.endswith(".."):
        return False
    body = word.rstrip(".").lstrip("\"'([{")
    if following[:1].isdigit() or following[:1].islower():
        return True
    if any(ch.isdigit() for ch in body):
        return False
    return "." in body or not _VOWEL_RE.search(body) or (len(body) <= 4 and body[:1].isupper())


def _break_kind(left: str, right: str) -> str | None:
    word = left.rstrip(CLOSERS)
    if word.endswith("."):
        return None if _is_abbreviation(word, right) else "sentence"
    if word[-1:] and word[-1] in SENTENCE_END:
        return "sentence"
    if word[-1:] and word[-1] in CLAUSE_END:
        return None if word[-2:-1].isdigit() and right[:1].isdigit() else "clause"
    if any(ch.isdigit() for ch in left + right):
        return None
    return "word"


def _breaks(text: str) -> list[tuple[int, int, str]]:
    found = []
    gaps = list(_GAP_RE.finditer(text))
    for index, gap in enumerate(gaps):
        previous_end = gaps[index - 1].end() if index else 0
        next_start = gaps[index + 1].start() if index + 1 < len(gaps) else len(text)
        kind = _break_kind(text[previous_end : gap.start()], text[gap.end() : next_start])
        if kind is not None:
            found.append((gap.start(), gap.end(), kind))
    return found


def _cut(text: str, limit: int) -> tuple[int, int, str] | None:
    total = text_width(text)
    if total <= limit:
        return None
    usable = [
        (start, end, kind)
        for start, end, kind in _breaks(text)
        if text_width(text[:start]) >= SHORTEST and text_width(text[end:]) >= SHORTEST
    ]
    fitting = [found for found in usable if text_width(text[: found[0]]) <= limit]
    for kind in ("sentence", "clause"):
        matching = [found for found in fitting if found[2] == kind]
        if matching:
            return matching[-1]
    if total <= limit * SLACK:
        return None
    return fitting[-1] if fitting else (usable[0] if usable else None)


def split_clauses(text: str, *, unfinished: bool = False) -> list[Clause]:
    rest = text
    if not any(ch.isalnum() for ch in text):
        return []
    clauses = []
    while (cut := _cut(rest, NEXT_WIDTH if clauses else FIRST_WIDTH)) is not None:
        _, end, kind = cut
        clauses.append(Clause(rest[:end], PAUSE_SEC[kind]))
        rest = rest[end:]
    tail_kind = "clause" if (unfinished and not rest.rstrip(CLOSERS + " \t\n").endswith(tuple(SENTENCE_END))) else "sentence"
    clauses.append(Clause(rest, PAUSE_SEC[tail_kind]))
    return clauses
