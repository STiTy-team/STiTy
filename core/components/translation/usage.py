import json
import os
from collections import deque
from pathlib import Path

from core.utils import logging

log = logging.getLogger(__name__)

UNSAVED_KEPT = 100_000


class UsageNotRecordable(Exception):
    pass


class UsageBook:
    """What each paid call cost, on disk and in the log.

    While the file cannot be written the log keeps the cost, and the lines are added to the
    file once it can. `ensure_recordable` refuses the next paid call only while there is a
    line that neither of them took.
    """

    def __init__(self, path: Path):
        self.path = path
        self.failures = 0
        self._unsaved: deque[dict] = deque(maxlen=UNSAVED_KEPT)
        self._lost: list[dict] = []

    @property
    def unsaved(self) -> int:
        return len(self._unsaved)

    @property
    def blocked(self) -> bool:
        return bool(self._lost)

    def record(self, line: dict) -> None:
        self._unsaved.append(line)
        saved = self._save()
        told = logging.tell(log, logging.INFO, "[USAGE-CALL] %s", json.dumps(line))
        if not saved and not told:
            self._lost.append(line)

    def ensure_recordable(self) -> None:
        if not self._lost or self._save():
            return
        while self._lost:
            if not logging.tell(log, logging.WARNING, "[USAGE-CALL] %s", json.dumps(self._lost[0])):
                raise UsageNotRecordable(f"no paid calls: usage can go neither to {self.path} nor to the log")
            self._lost.pop(0)

    def _save(self) -> bool:
        was_failing = len(self._unsaved) > 1
        try:
            if was_failing:
                self._append([self._unsaved[0]])
                self._unsaved.popleft()
            self._append(self._unsaved)
        except OSError as e:
            self.failures += 1
            if not was_failing:
                log.warning("[USAGE-UNSAVED] cannot write %s (%s); the log keeps the cost", self.path, e)
            return False
        self._unsaved.clear()
        self._lost.clear()
        if was_failing:
            log.info("[USAGE-SAVED] %s has every call again", self.path)
        return True

    def _append(self, lines) -> None:
        data = "".join(json.dumps(line) + "\n" for line in lines).encode()
        file = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            written = os.write(file, data)
            if written < len(data):
                os.ftruncate(file, os.fstat(file).st_size - written)
                raise OSError(f"only {written} of {len(data)} bytes fit")
        finally:
            os.close(file)


_books: dict[Path, UsageBook] = {}


def book(path: str | Path) -> UsageBook:
    path = Path(path).absolute()
    return _books.setdefault(path, UsageBook(path))


def status() -> dict:
    return {
        "usage_unsaved": sum(b.unsaved for b in _books.values()),
        "usage_write_failures": sum(b.failures for b in _books.values()),
        "paid_calls_blocked": sum(b.blocked for b in _books.values()),
    }
