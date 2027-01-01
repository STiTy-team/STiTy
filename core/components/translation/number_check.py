"""Does a translation still state every quantity of its source?

`stated` reads the source strictly and returns only quantities that are certain. `possible`
reads the translation generously and returns every value it could mean. A line fails only when
a certain source quantity has no counterpart.
"""

import re
from dataclasses import dataclass

from core.utils.numerics import AMOUNT, BIG, SINO, SINO_CHARS, SMALL, amount_to_int, sino_to_int

COUNTERS = (
    "퍼센트", "프로", "인분", "시간", "개월", "학년", "마리", "그릇", "접시", "박스", "봉지", "세트",
    "달러", "유로", "미터", "킬로", "센티", "그램", "리터", "가지", "군데", "조각", "테이블",
    "년", "명", "시", "분", "원", "병", "개", "잔", "살", "번", "층", "월", "일", "초", "달", "장",
    "대", "줄", "판", "캔", "팩", "주", "팀", "곳", "배", "점", "편", "권", "도", "박", "건",
)  # fmt: skip
SPLIT_SINGLE_COUNTERS = ("년", "명", "인분", "원", "층", "퍼센트", "프로", "개월", "학년", "분", "일", "도", "박")
GLUED_SINGLE_COUNTERS = ("년", "인분", "층", "퍼센트", "프로", "개월", "학년", "월")
GLUED_ORDER_COUNTERS = ("잔", "병", "개", "명", "그릇", "인분", "접시", "판", "캔")
NOT_COUNTED_NATIVELY = ("년", "월", "일", "원", "층", "도", "초", "퍼센트", "프로", "학년")
ENDINGS = (
    "이라고", "이라는", "이에요", "입니다", "이니까", "이었어요", "였어요", "이었는데", "인데요",
    "이거든요", "에서", "부터", "까지", "정도", "동안", "짜리", "마다", "이면", "이고", "이나", "이요",
    "예요", "인데", "하고", "이랑", "밖에", "으로", "주세요", "전에", "전", "후", "간", "쯤", "씩",
    "은", "는", "이", "가", "을", "를", "에", "의", "로", "만", "도", "요", "나", "랑", "면", "대", "과", "와",
)  # fmt: skip
ENDING = "(?:" + "|".join(ENDINGS) + "){0,3}"
COUNTER = "(" + "|".join(COUNTERS) + ")"
NATIVE_TENS = {
    "열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50,
    "예순": 60, "일흔": 70, "여든": 80, "아흔": 90,
}  # fmt: skip
NATIVE_ONES = {
    "하나": 1, "둘": 2, "셋": 3, "넷": 4, "한": 1, "두": 2, "세": 3, "네": 4, "석": 3, "넉": 4,
    "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9,
}  # fmt: skip
NATIVE = f"((?:{'|'.join(NATIVE_TENS)})?(?:{'|'.join(NATIVE_ONES)})?)"
STANDALONE = {"둘": 2, "셋": 3, "넷": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9}
DAYS = {"이틀": 2, "사흘": 3, "나흘": 4, "닷새": 5, "엿새": 6, "열흘": 10, "보름": 15}
ORDINALS = {"첫": 1, "첫째": 1, "둘째": 2, "셋째": 3, "넷째": 4}
RANGES = {
    "한두": (1, 2), "두세": (2, 3), "두서너": (2, 3, 4), "서너": (3, 4), "너댓": (4, 5),
    "네다섯": (4, 5), "대여섯": (5, 6), "예닐곱": (6, 7), "일고여덟": (7, 8),
}  # fmt: skip
SPOKEN_DIGITS = {**SINO, "공": 0, "영": 0}
GLUED_ORDER = re.compile(rf"[가-힣]{{2,}}?(셋|다섯|여섯|일곱|여덟|아홉|둘){ENDING}")
GLUED_COUNT = re.compile(
    rf"[가-힣]{{2,}}?(두|세|다섯|여섯|일곱|여덟|아홉|열)({'|'.join(GLUED_ORDER_COUNTERS)}){ENDING}"
)
LOANWORDS_IN_SET = re.compile(r"(리|프|에|드|카|칩|마인드|오프|트윈)셋")

ONES = {
    word: value
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
}
TENS = {
    word: 10 * value
    for value, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)
}
SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
NUMBER_WORDS = {*ONES, *TENS, *SCALES, "hundred"}
ALIASES = {
    "once": (1,), "single": (1,), "twice": (2,), "double": (2,), "both": (2,), "couple": (2,),
    "doubled": (2,), "doubles": (2,), "twofold": (2,), "tripled": (3,), "other": (2,), "clock": (24,),
    "yesterday": (2,), "tomorrow": (2,), "halved": (50, 0.5),
    "pair": (2,), "either": (2,), "triple": (3,), "thrice": (3,), "fortnight": (2, 14),
    "dozen": (12,), "half": (0.5, 30, 6, 50), "quarter": (15, 3, 4, 25, 45), "hour": (60,), "day": (24,),
    "week": (7,), "year": (12, 365), "century": (100,), "noon": (12,), "midnight": (12, 24),
    "sophomore": (2,), "junior": (3,), "senior": (4,), "teens": (10,), "completely": (100,),
    "totally": (100,), "absolutely": (100,),
    **{word[:-1] + "ies": (value,) for word, value in TENS.items()},
    **{
        month: (value,)
        for value, month in enumerate(
            "january february march april may june july august september october november december".split(), 1
        )
    },
}  # fmt: skip
ORDINAL_WORDS = {
    word: value
    for value, word in enumerate(
        "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
        "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(), 1
    )
} | {"thirtieth": 30}  # fmt: skip
KOREAN_ALIASES = {
    "반": (0.5, 30, 6, 50), "모레": (2,), "그저께": (2,), "격주": (2,), "일주일": (7, 1), "하루": (24, 1), "양쪽": (2,), "둘다": (2,), "부부": (2,),
    "두어": (2,), "정오": (12,), "자정": (12, 24), "세기": (100,), "다스": (12,), "시간": (60,),
}  # fmt: skip
SCALE_LETTERS = {"k": 10**3, "thousand": 10**3, "million": 10**6, "m": 10**6, "billion": 10**9, "b": 10**9, "hundred": 100, "trillion": 10**12}
DIGITS = re.compile(
    r"(?<![\d.,A-Za-z])(\d+(?:\.\d+)?)(?:\s*(hundred|thousand|million|billion|trillion)\b|([kKmMbB])(?![A-Za-z]))?"
)
NOT_A_QUANTITY = re.compile(
    r"\b0\d{1,2}[-. ]\d{3,4}[-. ]\d{4,5}\b|\b\d{5,}-\d+\b|\b24/7\b|\b[A-Za-z]+-?\d+\b|\b0\d+\b|\b\d+(?:\.\d+){2,}\b|\d+박\b|(?<!\d)[12] ?차(?![가-힣]*로)"
)
HALF_PAST = re.compile(
    r"\bhalf (?:past )?(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b"
    r"(?=\s*(?:$|[.,?!]|tomorrow|today|tonight|at|or|then|works|this|next|in the))",
    re.IGNORECASE,
)
TO_HOUR = re.compile(r"\b([a-z]+) to ([a-z]+|\d{1,2})\b")
AND_A_HALF = re.compile(r"\b([a-z]+|\d+) and a half(?: (hundred|thousand|million|billion))?")
LIMITED_COUNTERS = {"시": 24, "월": 12, "일": 31}
FOUR_NOT_YES = ("명", "시", "마리", "개월")
CLOCK = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
HOUR_24 = re.compile(r"(?<!\d)(1[3-9]|2[0-3]) ?시(?!간)")


@dataclass(frozen=True)
class Reading:
    value: float
    certain: bool
    start: int = 0
    end: int = 0
    written: str = ""
    parts: tuple[float, ...] = ()


@dataclass(frozen=True)
class NumberCheckResult:
    missing: tuple[float, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.missing


def check_numbers(source: str, translation: str) -> NumberCheckResult:
    wanted = _certain(source)
    if not wanted or not translation.strip():
        return NumberCheckResult()
    found = possible(translation)
    return NumberCheckResult(
        tuple(dict.fromkeys(r.value for r in wanted if r.value not in found and not found.intersection(r.parts)))
    )


def stated(text: str) -> list[float]:
    return [reading.value for reading in _certain(text)]


def _certain(text: str) -> list[Reading]:
    text = NOT_A_QUANTITY.sub(" ", _without_commas(text))
    values: list[float] = []
    for match in CLOCK.finditer(text):
        hour = float(match[1])
        values += [hour - 12 if hour > 12 else hour, float(match[2])]
    text = CLOCK.sub(" ", text)
    text = _take_amounts(text, values)
    values += _digits(text)
    readings = [Reading(v, True) for v in values]
    readings += [r for r in [*_korean(text), *_english(text)] if r.certain]
    return [r for r in readings if r.value >= 2]


SHORT_MILLIONS = re.compile(r"\d+\s*억\s*\d\s*천(?!\s*(?:[\d만백십]|[일이삼사오육칠팔구][십백천만]))")


def with_digits(text: str) -> str:
    """`text` with its numbers written so that they can be read in one way only."""
    text = HALF_PAST.sub(lambda m: f"{ONES[m[1].lower()]}:30", text)
    for reading in reversed(_english(text)):
        if reading.certain and reading.value >= 2:
            text = text[: reading.start] + reading.written + text[reading.end :]
    words = text.split()
    for reading in reversed(_korean(text)):
        if reading.certain and reading.value >= 2:
            closing = re.search(r"\W*$", words[reading.end - 1])[0]
            words[reading.start : reading.end] = [reading.written + closing]
    return SHORT_MILLIONS.sub(r"\g<0>만", " ".join(words))


def possible(text: str) -> set[float]:
    text = _without_commas(text)
    values: list[float] = []
    for match in CLOCK.finditer(text):
        values += [float(match[1]), float(match[1]) - 12, float(match[2])]
    values += [float(match[1]) - 12 for match in HOUR_24.finditer(text)]
    rest = _take_amounts(text, values)
    values += _digits(rest)
    values += [float(run) for run in re.findall(r"\d+", text)]
    values += [r.value for r in _korean(rest)]
    values += [r.value for r in _english(rest)]
    for minutes, hour in TO_HOUR.findall(text.lower()):
        after = int(hour) if hour.isdigit() else ONES.get(hour, 0)
        before = {"quarter": 15, "half": 30}.get(minutes) or ONES.get(minutes) or TENS.get(minutes) or 0
        values += [after - 1, 60 - before]
    for whole, scale in AND_A_HALF.findall(text.lower()):
        number = ONES.get(whole, int(whole) if whole.isdigit() else 0) + 0.5
        values += [number * SCALE_LETTERS.get(scale, 1)]
    for word in re.findall(r"[a-z]+", text.lower()):
        singular = word[:-3] + "y" if word == "centuries" else word.removesuffix("s")
        values += [*ALIASES.get(word, ()), *ALIASES.get(singular, ())]
    for word, meanings in KOREAN_ALIASES.items():
        if word in text:
            values += meanings
    for unit, size in ((r"week|주|days|일", 7), (r"year|년|months|개월", 12)):
        if re.search(unit, text.lower()):
            values += [v * size for v in values] + [v / size for v in values]
    return {float(v) for v in values}


def _without_commas(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)


def _take_amounts(text: str, values: list[float]) -> str:
    def take(match: re.Match) -> str:
        amount = match[0]
        short = re.fullmatch(r"(\d+)\s*억\s*(\d)\s*천\s*", amount)
        if short and not text[match.end():].startswith("만"):
            values.append(float(int(short[1]) * 10**8 + int(short[2]) * 10**7))
        else:
            values.append(float(amount_to_int(amount)))
        return " "

    text = re.sub(
        r"(\d+\.\d+)\s*([억만천])",
        lambda m: values.append(round(float(m[1]) * {**BIG, **SMALL}[m[2]], 2)) or " ",
        text,
    )
    def take_mixed(match: re.Match) -> str:
        if not _well_formed(match[3]):
            return match[0]
        values.append(float(int(match[1]) * BIG[match[2]] + sino_to_int(match[3])))
        return " "

    text = re.sub(rf"(\d+)([만억])\s*([{SINO_CHARS}]{{2,}})(?=\s*{COUNTER})", take_mixed, text)
    return AMOUNT.sub(take, text)


def _digits(text: str) -> list[float]:
    values = []
    for number, word, letter in DIGITS.findall(text):
        scale = SCALE_LETTERS.get((word or letter).lower(), 1)
        values.append(round(float(number) * scale, 4))
    return values


def _well_formed(numeral: str) -> bool:
    last_small, last_big = 10**4, 10**12
    for char in numeral:
        if char in SMALL:
            if SMALL[char] >= last_small:
                return False
            last_small = SMALL[char]
        elif char in BIG:
            if BIG[char] >= last_big:
                return False
            last_big, last_small = BIG[char], 10**4
    return sino_to_int(numeral) is not None


def _native_value(word: str) -> int | None:
    for tens, value in NATIVE_TENS.items():
        if word == tens:
            return value
        if word.startswith(tens) and word[len(tens):] in NATIVE_ONES:
            return value + NATIVE_ONES[word[len(tens):]]
    return NATIVE_ONES.get(word)


def _korean(text: str) -> list[Reading]:
    tokens = [(re.sub(r"^\W+|\W+$", "", raw), bool(re.search(r"\W$", raw))) for raw in text.split()]
    found: list[Reading] = []
    at = 0
    while at < len(tokens):
        used = _sino_run(tokens, at, found)
        if not used:
            _native(tokens, at, found)
            used = 1
        at += used
    return found


def _sino_run(tokens: list[tuple[str, bool]], at: int, found: list[Reading]) -> int:
    numeral, used = "", 0
    pieces: list[str] = []
    while at + used < len(tokens):
        word, closed = tokens[at + used]
        if not word or not re.fullmatch(f"[{SINO_CHARS}]+", word):
            break
        if numeral and not _well_formed(numeral + word):
            break
        numeral, used = numeral + word, used + 1
        pieces.append(word)
        if closed:
            break
    after, _ = tokens[at + used] if at + used < len(tokens) and not (used and tokens[at + used - 1][1]) else ("", True)
    glued = re.match(rf"([{SINO_CHARS}]+?){COUNTER}{ENDING}$", after) or re.match(
        rf"([{SINO_CHARS}]+){ENDING}$", after
    )
    if glued and (not numeral or _well_formed(numeral + glued[1])):
        rest = after[len(glued[1]) :]
        numeral, used = numeral + glued[1], used + 1
        pieces.append(glued[1])
        counter, split = (glued[2] if glued.re.groups > 1 else ""), False
    else:
        match = re.match(rf"{COUNTER}{ENDING}$", after)
        counter, split, rest = (match[1] if match else ""), True, ""
    if not numeral:
        return 0
    spoken = [SPOKEN_DIGITS[c] for c in numeral if c in SPOKEN_DIGITS]
    if not _well_formed(numeral):
        found += [Reading(float(v), False) for v in spoken]
        return used
    value = float(sino_to_int(numeral))
    if len(numeral) == 1:
        allowed = SPLIT_SINGLE_COUNTERS if split else GLUED_SINGLE_COUNTERS
        certain = counter in allowed and numeral not in "이일" and (numeral != "만" or counter == "원")
    else:
        has_place = any(c in SMALL or c in BIG for c in numeral)
        certain = has_place and (bool(counter) or (len(numeral) >= 3 and split))
        if not counter and numeral.endswith("일"):
            certain = False
            found.append(Reading(float(sino_to_int(numeral[:-1])), False))
    full_years = len(pieces) > 1 and pieces[0] == "만" and counter != "원"
    this_one = len(pieces) > 1 and pieces[0] == "이"
    too_big = value > LIMITED_COUNTERS.get(counter, value)
    countless = numeral == "오만" and counter == "가지"
    certain = certain and not (full_years or this_one or too_big or countless)
    parts = tuple(float(sino_to_int(p) or 0) for p in pieces) if len(pieces) > 1 else ()
    found.append(Reading(value, certain, at, at + used, f"{value:.0f}{rest}", parts))
    return used


def _native(tokens: list[tuple[str, bool]], at: int, found: list[Reading]) -> None:
    word, closed = tokens[at]
    after = tokens[at + 1][0] if at + 1 < len(tokens) and not closed else ""
    for name, values in RANGES.items():
        if word.startswith(name):
            found += [Reading(float(v), False) for v in values]
            return
    for name, value in DAYS.items():
        if re.fullmatch(name + ENDING, word):
            found.append(Reading(float(value), True, at, at + 1, f"{value}일{word[len(name) :]}"))
            return
    for name, value in ORDINALS.items():
        if word.startswith(name):
            found.append(Reading(float(value), False))
            return
    if word in NATIVE_TENS and not closed:
        joined = re.fullmatch(rf"({'|'.join(NATIVE_ONES)}){COUNTER}?{ENDING}", after)
        later = tokens[at + 2][0] if at + 2 < len(tokens) else ""
        if joined and (joined[2] or re.match(rf"{COUNTER}{ENDING}$", later)):
            value = NATIVE_TENS[word] + NATIVE_ONES[joined[1]]
            tokens[at + 1] = ("", True)
            after_hundreds = at > 0 and tokens[at - 1][0].endswith(("백", "천", "만"))
            certain = not after_hundreds and (word, joined[1]) != ("열", "한")
            found.append(Reading(float(value), certain, at, at + 2, f"{value}{after[len(joined[1]) :]}"))
            return
    value = _native_value(word)
    if value is not None:
        match = re.match(rf"{COUNTER}{ENDING}$", after)
        counted = bool(match) and match[1] not in NOT_COUNTED_NATIVELY
        counted = counted and (word != "네" or match[1] in FOUR_NOT_YES)
        found.append(Reading(float(value), counted or word in STANDALONE, at, at + 1, str(value)))
        return
    match = re.fullmatch(rf"{NATIVE}{COUNTER}?(번째|째)?{ENDING}", word)
    if match and match[1]:
        value = _native_value(match[1])
        if value is not None:
            counted = bool(match[2]) and match[2] not in NOT_COUNTED_NATIVELY
            certain = not match[3] and (counted or match[1] in STANDALONE)
            certain = certain and not word.startswith(("네", "세대", "한"))
            found.append(Reading(float(value), certain, at, at + 1, f"{value}{word[len(match[1]) :]}"))
        return
    match = GLUED_COUNT.fullmatch(word) or GLUED_ORDER.fullmatch(word)
    if match and not LOANWORDS_IN_SET.search(word) and not word[: match.start(1)].endswith("만"):
        value = _native_value(match[1])
        written = f"{word[: match.start(1)]} {value}{word[match.end(1) :]}"
        found.append(Reading(float(value), True, at, at + 1, written))
    elif re.fullmatch("[공영일이삼사오육칠팔구]{3,}", word):
        found += [Reading(float(SPOKEN_DIGITS[c]), False) for c in word]


def _english(text: str) -> list[Reading]:
    spans = list(re.finditer(r"[a-z]+|[^\sa-z'-]", text.lower()))
    words = [span[0] for span in spans]
    found: list[Reading] = []
    at = 0
    while at < len(words):
        if words[at] in ORDINAL_WORDS:
            value = ORDINAL_WORDS[words[at]]
            found.append(Reading(float(value), False))
            if at and words[at - 1] in TENS:
                found.append(Reading(float(TENS[words[at - 1]] + value), False))
            at += 1
            continue
        if words[at] not in NUMBER_WORDS:
            at += 1
            continue
        end = at + 1
        while end < len(words) and _continues(words, end):
            end += 1
        before = words[at - 1] if at else ""
        after = words[end] if end < len(words) else ""
        values, certain = _english_values(words[at:end], after=after)
        hyphenated = text[spans[end - 1].end() :].startswith("-") and end - at > 1
        loose = before in ("or", "to", "cloud") or after in ("or", "to") or words[end : end + 3] == ["and", "a", "half"]
        certain = certain and not hyphenated and not loose
        found += [
            Reading(float(v), certain, spans[at].start(), spans[end - 1].end(), f"{v:g}" if v < 10**6 else f"{v:.0f}")
            for v in values
        ]
        at = end
    return found


def _continues(words: list[str], at: int) -> bool:
    if words[at] in NUMBER_WORDS:
        return True
    followed = at + 1 < len(words) and words[at + 1] in NUMBER_WORDS
    return followed and (
        words[at] == "point" or (words[at] == "and" and (words[at - 1] in SCALES or words[at - 1] == "hundred"))
    )


def _english_values(run: list[str], *, after: str) -> tuple[list[float], bool]:
    if "point" in run:
        cut = run.index("point")
        whole = _english_pieces(run[:cut])
        decimals = "".join(str(ONES[w]) for w in run[cut + 1 :] if ONES.get(w, 10) < 10)
        if len(whole) != 1 or not decimals:
            return whole, False
        scale = next((SCALES[w] for w in run[cut + 1 :] if w in SCALES), 1)
        return [round(float(f"{whole[0]}.{decimals}") * scale, 4)], True
    pieces = _english_pieces(run)
    if len(pieces) == 1:
        bare_scale = run[0] not in ONES and run[0] not in TENS
        return pieces, after not in ORDINAL_WORDS and not bare_scale
    joined = [int("".join(map(str, pieces)))] if len(pieces) <= 4 else []
    return pieces + joined, False


def _english_pieces(run: list[str]) -> list[int]:
    pieces: list[int] = []
    total, section, room = 0, 0, 10**4
    started = False
    for word in run:
        if word == "and":
            continue
        if word in SCALES:
            total, section, room = total + (section or 1) * SCALES[word], 0, 10**4
        elif word == "hundred":
            section, room = (section or 1) * 100, 100
        else:
            value = ONES.get(word, TENS.get(word, 0))
            if value >= room or (started and value == 0):
                pieces.append(total + section)
                total, section = 0, 0
            section += value
            room = 10 if word in TENS else 0
        started = True
    return [*pieces, total + section] if started else pieces
