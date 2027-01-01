import re

from core.components.registry import Transcribed

NON_WORD = re.compile(r"[^\w]")
UNSPACED = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
LOOP_WORD = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]|[^\s\u3040-\u30ff\u4e00-\u9fff]+")
LOOP_EDGE = " ,.!?;:、，。！？"
MIN_NEWCOMER_WORDS = 4
MIN_WORDS_OUTSIDE_LOOP = 4
MAX_LOOP_WORDS = 8
LOOP_REPEATS = 4
SUNG_ABOVE = -0.15
MIN_LOOPED_WORDS = 8


def norm_token(token: str) -> str:
    return NON_WORD.sub("", token.lower())


def spoken_length(text: str) -> float:
    unspaced = len(UNSPACED.findall(text))
    return unspaced / 2 if unspaced else len(text.split())


def find_loop(text: str) -> tuple[int, int] | None:
    found = [(norm_token(m.group()), m.start(), m.end()) for m in LOOP_WORD.finditer(text)]
    found = [word for word in found if word[0]]
    longest = None
    for size in range(1, MAX_LOOP_WORDS + 1):
        run = 0
        for i in range(size, len(found)):
            run = run + 1 if found[i][0] == found[i - size][0] else 0
            if run >= size * (LOOP_REPEATS - 1) and run + size >= MIN_LOOPED_WORDS:
                if longest is None or run + size > longest[0]:
                    longest = (run + size, found[i - run - size + 1][1], found[i][2])
    return longest and longest[1:]


def is_looping(text: str) -> bool:
    return find_loop(text) is not None


def outside_loops(text: str) -> str:
    while loop := find_loop(text):
        text = f"{text[: loop[0]].rstrip()} {text[loop[1] :].lstrip(LOOP_EDGE)}".strip()
    return text


class QualityGate:
    def __init__(
        self,
        *,
        min_confidence: float | None = None,
        newcomer_confidence: float | None = None,
        unclear_confidence: float | None = None,
    ):
        self.min_confidence = min_confidence
        self.newcomer_confidence = newcomer_confidence
        self.unclear_confidence = unclear_confidence

    def is_doubtful(self, text: str, confidence: float | None, context: list[str]) -> bool:
        if self.min_confidence is None:
            return False
        if confidence is not None and confidence < self.min_confidence:
            return True
        is_long = len(text.split()) * LOOP_REPEATS >= MIN_LOOPED_WORDS
        repeats = context[-(LOOP_REPEATS - 1) :] == [text] * (LOOP_REPEATS - 1)
        return is_looping(text) or (is_long and repeats)

    def is_newcomer(self, language: str, met: frozenset[str]) -> bool:
        return self.newcomer_confidence is not None and bool(language) and language not in met

    def is_unproven(
        self,
        item: Transcribed,
        met: frozenset[str],
        home: frozenset[str],
    ) -> bool:
        if (
            self.newcomer_confidence is None
            or item.confidence is None
            or not item.language
            or item.language in home
        ):
            return False
        if item.language in met:
            return False
        return item.confidence < self.newcomer_confidence or spoken_length(item.original) < MIN_NEWCOMER_WORDS

    def is_sung(self, singing: float | None) -> bool:
        return singing is not None and singing > SUNG_ABOVE

    def is_unclear(self, confidence: float | None) -> bool:
        return (
            self.unclear_confidence is not None
            and confidence is not None
            and confidence < self.unclear_confidence
        )
