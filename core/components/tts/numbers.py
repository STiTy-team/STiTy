import re
from decimal import Decimal

CURRENCY = {
    "en": {"$": "dollars", "₩": "won", "€": "euros", "£": "pounds", "¥": "yen"},
    "ko": {"$": "달러", "₩": "원", "€": "유로", "£": "파운드", "¥": "엔"},
}
RANGE_WORD = {"en": " to ", "ko": "에서 "}
SPELLED_FROM = 1000
YEARS = range(1100, 2100)
LARGEST = 10**16

EN_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
EN_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
EN_GROUPS = ("", " thousand", " million", " billion", " trillion", " quadrillion")
KO_DIGITS = "영일이삼사오육칠팔구"
KO_PLACES = ("", "십", "백", "천")
KO_GROUPS = ("", "만", "억", "조")
KO_SCALES = "천만억조"
KO_PIECE = "조각"
SUFFIXES = {"k": (10**3, "thousand"), "m": (10**6, "million"), "b": (10**9, "billion"), "bn": (10**9, "billion")}

EN_SCALES_RE = re.compile(r"^\s+(?:thousand|million|billion|trillion)\b", re.IGNORECASE)
_INTEGER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_RANGE_RE = re.compile(r"(?<=\d)\s*[~〜～–]\s*(?=\d)")
_CURRENCY_RE = re.compile(
    rf"([$₩€£¥])\s?({_INTEGER}(?:\.\d+)?)(?![\d,.]*\d)((?:\s(?:thousand|million|billion|trillion)\b|\s?[천만억조]+|(?:[Bb]n|[KkMmBb])(?![A-Za-z]))?)(?![A-Za-z]|-\d)"
)
_NUMBER_RE = re.compile(rf"(?<![A-Za-z\d.,:/-])({_INTEGER})(\.\d+)?(?![A-Za-z\d]|[,:/-]\d|\.\d)(\s?%)?")


def _english_below_thousand(number: int) -> str:
    words = []
    if number >= 100:
        words += [EN_ONES[number // 100], "hundred"]
        number %= 100
    if number >= 20:
        tens = EN_TENS[number // 10 - 2]
        words.append(f"{tens}-{EN_ONES[number % 10]}" if number % 10 else tens)
    elif number:
        words.append(EN_ONES[number])
    return " ".join(words)


def _korean_below_ten_thousand(number: int) -> str:
    digits = [(place, number // 10**place % 10) for place in (3, 2, 1, 0)]
    return "".join(
        ("" if digit == 1 and place else KO_DIGITS[digit]) + KO_PLACES[place]
        for place, digit in digits
        if digit
    )


def _groups(number: int, size: int) -> list[tuple[int, int]]:
    groups = []
    while number:
        groups.append((len(groups), number % size))
        number //= size
    return [group for group in reversed(groups) if group[1]]


def integer_words(number: int, lang: str) -> str:
    if number == 0:
        return KO_DIGITS[0] if lang == "ko" else EN_ONES[0]
    if lang == "ko":
        words = " ".join(
            _korean_below_ten_thousand(part) + KO_GROUPS[index]
            for index, part in _groups(number, 10_000)
        )
        return words.removeprefix("일") if 10_000 <= number < 20_000 else words
    return " ".join(
        _english_below_thousand(part) + EN_GROUPS[index] for index, part in _groups(number, 1000)
    )


def _year_words(year: int) -> str:
    century, rest = divmod(year, 100)
    if century % 10 == 0 and rest < 10:
        return integer_words(year, "en")
    if rest == 0:
        return f"{EN_ONES[century]} hundred"
    return f"{integer_words(century, 'en')} {'oh ' if rest < 10 else ''}{integer_words(rest, 'en')}"


def _digit_words(digits: str, lang: str) -> str:
    if lang == "ko":
        return " 점 " + "".join(KO_DIGITS[int(digit)] for digit in digits)
    return " point " + " ".join(EN_ONES[int(digit)] for digit in digits)


def spell_numbers(text: str, lang: str) -> str:
    if lang not in CURRENCY:
        return text

    def move_currency(match: re.Match) -> str:
        symbol, amount, scale = match.groups()
        unit = CURRENCY[lang][symbol]
        suffix = SUFFIXES.get(scale.lower())
        if lang == "ko":
            if suffix:
                amount, scale = f"{Decimal(amount.replace(',', '')) * suffix[0]:f}", ""
                amount = amount.rstrip("0").rstrip(".") if "." in amount else amount
            return f"{amount}{scale}{unit}"
        if suffix:
            scale = f" {suffix[1]}"
        if amount == "1" and not scale:
            unit = unit.removesuffix("s")
        return f"{amount}{scale} {unit}"

    def spell(match: re.Match) -> str:
        integer, decimals, percent = match.groups()
        number = int(integer.replace(",", ""))
        following = text_now[match.end() : match.end() + 1]
        counts_pieces = text_now.startswith(KO_PIECE, match.end())
        has_scale = bool(following) and following in KO_SCALES and not counts_pieces
        en_scaled = lang == "en" and (bool(percent) or (number >= 100 and not decimals and bool(EN_SCALES_RE.match(text_now[match.end() :]))))
        scaled = (lang == "ko" and bool(percent or (has_scale and number > 1))) or en_scaled
        is_year = lang == "en" and "," not in integer and not decimals and not percent and number in YEARS
        has_leading_zero = integer.startswith("0") and integer != "0"
        is_large = SPELLED_FROM <= number < LARGEST
        if is_year:
            return _year_words(number)
        if has_leading_zero or not (is_large or scaled or decimals):
            return match[0]
        words = integer_words(number, lang)
        if decimals:
            words += _digit_words(decimals[1:], lang)
        if lang != "ko":
            if percent:
                return f"{words} percent"
            return words
        if percent:
            return f"{words} 퍼센트"
        return f"{words} " if following.isalpha() and following not in KO_SCALES else words

    text = _RANGE_RE.sub(RANGE_WORD[lang], text)
    text_now = _CURRENCY_RE.sub(move_currency, text)
    return _NUMBER_RE.sub(spell, text_now)
