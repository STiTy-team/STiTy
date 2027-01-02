import re

from .numbers import EN_ONES, integer_words, spell_numbers

EN_MONTHS = (
    "January February March April May June July August September October November December"
).split()
EN_MONTHS_SHORT = {month[:3]: month for month in EN_MONTHS if month != "May"} | {"Sept": "September"}
EN_UNITS = {
    "km/h": "kilometers per hour",
    "km": "kilometers",
    "cm": "centimeters",
    "mm": "millimeters",
    "m²": "square meters",
    "㎡": "square meters",
    "kg": "kilograms",
    "ml": "milliliters",
    "mL": "milliliters",
    "min": "minutes",
    "°C": "degrees Celsius",
    "℃": "degrees Celsius",
    "°F": "degrees Fahrenheit",
    "GB": "gigabytes",
    "MB": "megabytes",
}
KO_UNITS = {
    "km": "킬로미터",
    "cm": "센티미터",
    "mm": "밀리미터",
    "m²": "제곱미터",
    "㎡": "제곱미터",
    "kg": "킬로그램",
    "ml": "밀리리터",
    "mL": "밀리리터",
    "°C": "도",
    "℃": "도",
    "GB": "기가바이트",
    "MB": "메가바이트",
}
KO_PHONE_DIGITS = "공일이삼사오육칠팔구"
KO_LETTERS = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "에이 비 씨 디 이 에프 지 에이치 아이 제이 케이 엘 엠 엔 오 피 큐 알 에스 티 유 브이 더블유 엑스 와이 지".split(),
    )
)
KO_ONES = ("", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉")
KO_TENS = ("", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")

_ALONE = r"(?<![A-Za-z\d.,:/~-])"
_PHONE_RE = re.compile(r"(?<![\d-])0\d{1,2}([-. ])\d{3,4}\1\d{4}(?!\d)")
_DATE_RE = re.compile(r"(?<![\d./-])((?:19|20)\d\d)([-./])(1[0-2]|0?[1-9])\2(3[01]|[12]\d|0?[1-9])(?![\d/-]|\.\d)")
_TIME_RE = re.compile(rf"{_ALONE}([01]?\d|2[0-3]):([0-5]\d)(?![\d:])(\s?[AaPp]\.?[Mm]\b\.?)?")
_MINUS_RE = re.compile(r"(?<![^\s(])[-−](?=\d)")
_EN_CENTS_RE = re.compile(r"\$(\d[\d,]*)\.(\d\d)(?![\d%]|\s?(?:[KkMmBb]|thousand|million|billion|trillion)\b)")
_EN_MONTH_RE = re.compile(r"\b(" + "|".join(EN_MONTHS_SHORT) + r")\b\.?(?=\s\d)")
_DOMAIN_RE = re.compile(r"(?<=[A-Za-z\d])\.(?=(?:com|net|org|io|ai|kr|co)\b)")
_DASH_RE = re.compile(r"\s*—\s*")
_KO_COUNT_RE = re.compile(
    rf"{_ALONE}(?<!제)([1-9]\d?)(\s?)(?=시간|시(?!즌|리즈)|명|개(?![월국년])|살|병(?!원)|잔(?!치)|권|마리|가지|사람|군데|달(?!러)|번째)"
)
_KO_FROST_RE = re.compile(r"(?<![^\s(])(?:영하\s*)?[-−](?=[\d.]+\s?(?:°C|℃|도))")
_KO_EMERGENCY_RE = re.compile(r"(?<![\d.,-])11([29])(?=에|로|\s?(?:구급|신고))")
_KO_MONTH_RE = re.compile(r"(?<!\d)(6|10)(?=월)")
_KO_LETTERS_RE = re.compile(r"(?<![A-Za-z])[A-Z]{2,5}(?![A-Za-z])")
_KO_LONE_JAMO_RE = re.compile(r"[ㄱ-ㅣ]+")


def _units_re(units: dict[str, str]) -> re.Pattern:
    names = "|".join(re.escape(unit) for unit in sorted(units, key=len, reverse=True))
    return re.compile(rf"(?<=\d)\s?({names})(?![A-Za-z\d/²])")


_EN_UNITS_RE = _units_re(EN_UNITS)
_KO_UNITS_RE = _units_re(KO_UNITS)
_KO_SPEED_RE = re.compile(r"(\d[\d,.]*)\s?km/h")


def _digits(groups: str, names, joiner: str) -> str:
    return ", ".join(joiner.join(names[int(d)] for d in group) for group in re.findall(r"\d+", groups))


def _plural(amount: int, unit: str) -> str:
    return f"{integer_words(amount, 'en')} {unit}{'' if amount == 1 else 's'}"


def _ordinal(day: int) -> str:
    return f"{day}{'th' if day in (11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th')}"


def _english_money(match: re.Match) -> str:
    dollars, cents = int(match[1].replace(",", "")), int(match[2])
    parts = [_plural(dollars, "dollar")] if dollars or not cents else []
    if cents:
        parts.append(_plural(cents, "cent"))
    return " and ".join(parts)


def _english_time(match: re.Match) -> str:
    hour, minute = int(match[1]), int(match[2])
    half = (match[3] or "").replace(".", "").strip().upper()
    if not half and hour > 12:
        hour, half = hour - 12, "PM"
    words = [EN_ONES[hour] if hour <= 12 else str(hour)]
    if minute:
        words += ["oh", EN_ONES[minute]] if minute < 10 else [integer_words(minute, "en")]
    elif not half:
        words.append("o'clock")
    return " ".join([*words, half]).strip()


def _english(text: str) -> str:
    text = _PHONE_RE.sub(lambda m: _digits(m[0], EN_ONES, " "), text)
    text = _DATE_RE.sub(lambda m: f"{EN_MONTHS[int(m[3]) - 1]} {_ordinal(int(m[4]))}, {m[1]}", text)
    text = _TIME_RE.sub(_english_time, text)
    text = _EN_CENTS_RE.sub(_english_money, text)
    text = _EN_MONTH_RE.sub(lambda m: EN_MONTHS_SHORT[m[1]], text)
    text = _MINUS_RE.sub("minus ", text)
    text = _EN_UNITS_RE.sub(lambda m: f" {EN_UNITS[m[1]]}", text)
    text = re.sub(r"\bvs\.?(?=\s)", "versus", text)
    text = re.sub(r"(?<![.?!]\s)\bNo\.\s?(?=\d)", "number ", text)
    text = re.sub(r"\betc\.", "et cetera", text)
    text = re.sub(r"\bapprox\.", "approximately", text)
    return _DOMAIN_RE.sub(" dot ", text).replace("&", " and ")


def _korean_count(match: re.Match) -> str:
    number = int(match[1])
    if number == 1 and match.string.startswith("번째", match.end()):
        return "첫 "
    is_hour = match.string[match.end()] == "시" and match.string[match.end() : match.end() + 2] != "시간"
    if is_hour and number > 12:
        return match[0]
    words = "스무" if number == 20 else KO_TENS[number // 10] + KO_ONES[number % 10]
    return f"{words} "


def _korean_time(match: re.Match) -> str:
    hour, minute = int(match[1]), int(match[2])
    return f"{hour}시" + (f" {minute}분" if minute else "")


def _korean(text: str) -> str:
    text = _PHONE_RE.sub(lambda m: _digits(m[0], KO_PHONE_DIGITS, ""), text)
    text = _KO_EMERGENCY_RE.sub(lambda m: "일일" + KO_PHONE_DIGITS[int(m[1])], text)
    text = _DATE_RE.sub(lambda m: f"{m[1]}년 {int(m[3])}월 {int(m[4])}일", text)
    text = _TIME_RE.sub(_korean_time, text)
    text = _KO_SPEED_RE.sub(r"시속 \1km", text)
    text = _KO_FROST_RE.sub("영하 ", text)
    text = _MINUS_RE.sub("마이너스 ", text)
    text = _KO_UNITS_RE.sub(lambda m: f" {KO_UNITS[m[1]]}", text)
    text = _KO_COUNT_RE.sub(_korean_count, text)
    text = _KO_MONTH_RE.sub(lambda m: "유" if m[1] == "6" else "시", text)
    text = _KO_LETTERS_RE.sub(
        lambda m: "오케이" if m[0] == "OK" else "".join(KO_LETTERS[letter] for letter in m[0]), text
    )
    text = _DOMAIN_RE.sub(" 닷 ", text).replace("@", " 골뱅이 ")
    return _KO_LONE_JAMO_RE.sub("", text)


def spoken_text(text: str, lang: str) -> str:
    text = _DASH_RE.sub(", ", text)
    if lang == "en":
        text = _english(text)
    elif lang == "ko":
        text = _korean(text)
    return spell_numbers(text, lang)
