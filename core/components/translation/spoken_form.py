import asyncio

from core.utils import logging

from .api import ApiTranslation
from .number_check import check_numbers

log = logging.getLogger(__name__)

ANSWER_WITHIN_SEC = 1.5
SHORTEST_LINE = 12
LANGUAGES = {"ko": "Korean"}
QUESTION_MARKS = "?？"

PROMPT = (
    "You shorten {language} lines that an interpreter is about to say aloud while running late. "
    "Rewrite the line in {language} so it takes clearly less time to say, about three quarters of the length when possible. "
    "Keep every number, name, place, negation, question, condition and who does what. "
    "Keep words that make a number or a claim less exact, such as 정도, 약, 쯤, 아마 and 것 같아요. "
    "Keep the same politeness level and correct grammar. "
    "Drop fillers, repeated words and false starts, and use shorter wording. Never add anything, never answer the line. "
    "An unfinished line stays unfinished. If it cannot be shortened safely, return it unchanged. Output only the line."
)


def is_safe(line: str, short: str) -> bool:
    if not any(ch.isalnum() for ch in short) or len(short) >= len(line):
        return False
    if any(mark in short for mark in QUESTION_MARKS) != any(mark in line for mark in QUESTION_MARKS):
        return False
    return check_numbers(line, short).ok and check_numbers(short, line).ok


class SpokenForm:
    def __init__(self, settings: dict):
        cloud_only = {k: v for k, v in settings.items() if k != "local_fallback"}
        self._api = ApiTranslation(cloud_only, cfg=None)

    async def load(self) -> None:
        await self._api.load()

    async def close(self) -> None:
        await self._api.close()

    async def shorten(self, line: str, language: str) -> str | None:
        line = line.strip()
        if language not in LANGUAGES or len(line) < SHORTEST_LINE:
            return None
        messages = [
            {"role": "system", "content": PROMPT.format(language=LANGUAGES[language])},
            {"role": "user", "content": line},
        ]
        try:
            short = await asyncio.wait_for(self._api._chat(messages, self._api.model), ANSWER_WITHIN_SEC)
        except TimeoutError:
            log.warning("[USAGE-UNKNOWN] left 1 shortening call to %s unfinished", self._api.model)
            return None
        except Exception as e:
            log.warning("[SPOKEN-FORM] kept the full line: %r", e)
            return None
        short = short.strip()
        return short if is_safe(line, short) else None
