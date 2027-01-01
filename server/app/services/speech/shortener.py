import asyncio
from collections import Counter
from typing import Protocol

from core.components.translation import translators
from core.components.translation.spoken_form import SpokenForm
from core.utils import langs, logging

from app.config import ServerConfig
from app.models.conversation import Inbox, LineShortened
from app.services.metrics import METRICS

log = logging.getLogger(__name__)

MAX_ASKED_AT_ONCE = 4
MAX_TEXT_LENGTH = 400


class Form(Protocol):
    async def load(self) -> None: ...

    async def shorten(self, line: str, language: str) -> str | None: ...

    async def close(self) -> None: ...


def spoken_form(config: ServerConfig) -> Form | None:
    translation = config.stity.pipeline.options.get("translation")
    if not config.tts.shorten_waiting_lines or not isinstance(translation, dict):
        return None
    settings = {k: v for k, v in translation.items() if k != "name"}
    if translation.get("name") != "api":
        return None
    return SpokenForm(translators.get("api").validate(settings, kind="translation"))


class LineShortener:
    def __init__(self, form: Form | None):
        self._form = form
        self._up = False
        self._asked: Counter[str] = Counter()
        self._tasks: set[asyncio.Task] = set()

    @property
    def ready(self) -> bool:
        return self._up

    async def start(self) -> None:
        if self._form is None:
            return
        try:
            await self._form.load()
        except Exception:
            log.exception("Waiting lines are spoken in full: shortening did not start")
            return
        self._up = True

    async def close(self) -> None:
        was_up, self._up = self._up, False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if was_up:
            await self._form.close()

    def ask(self, participant_id: str, inbox: Inbox, *, line_id: str, text: str, language: str) -> None:
        if not self._up or len(text) > MAX_TEXT_LENGTH or self._asked[participant_id] >= MAX_ASKED_AT_ONCE:
            return
        self._asked[participant_id] += 1
        task = asyncio.create_task(self._answer(inbox, line_id, text, langs.norm_code(language.split("-")[0])))
        self._tasks.add(task)
        task.add_done_callback(lambda done: self._done(participant_id, done))

    def _done(self, participant_id: str, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        self._asked[participant_id] -= 1
        if not self._asked[participant_id]:
            del self._asked[participant_id]

    async def _answer(self, inbox: Inbox, line_id: str, text: str, language: str) -> None:
        try:
            short = await self._form.shorten(text, language)
        except Exception:
            log.exception("Shortening a line failed")
            return
        METRICS.inc("stity_speech_lines_shortened_total" if short else "stity_speech_lines_kept_full_total")
        if short:
            inbox.put(LineShortened(line_id, short))
