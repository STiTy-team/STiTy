"""Human lines. `log.debug`, `log.info`, `log.warning`, `log.error` -- nothing else.

A line starts with its tag in brackets and reads as a sentence:

    log.info("[DEDUP-SKIP] rule=%s text=%r", rule, text)

The tag is lifted out into a field of its own on the way to the stream, so it can be
filtered on without anyone parsing prose. Numbers that get plotted or scored do not
belong in the sentence -- those are data, and data is returned, not logged.

What people said goes through `said`, which shows only its length:

    log.info("[DEDUP-SKIP] rule=%s text=%r", rule, logging.said(text))

`STITY_LOG_SPEECH=1` or `configure(show_speech=True)` shows the words, in the processes
this one starts too.

A full disk must not turn a log line into an error, so a line that cannot be written is
lost. `tell` is for a line that must not be lost: it answers whether any output took it.
"""

import logging
import os
import re
import threading

# re-exported so `from core.utils import logging` is a superset of the parts of the
# standard module app code touches, and nothing has to import both.
from logging import (  # noqa: F401
    CRITICAL,
    DEBUG,
    ERROR,
    INFO,
    WARNING,
    getLogger,
)

from rich.console import Console
from rich.markup import escape

from core.utils import env, stream

STREAM_LEVEL = INFO

TAG = re.compile(r"^\[([A-Z][A-Z0-9_-]*)\]\s*")

NOISY_LOGGERS = (
    "mosestokenizer",
    "vllm",
    "torch",
    "transformers",
    "httpx",
    "httpcore",
    "openai",
    "filelock",
    "urllib3",
    "asyncio",
    "numba",
    "matplotlib",
)

LEVEL_STYLES = {
    "DEBUG": "cyan",
    "INFO": "green",
    "WARNING": "yellow",
    "ERROR": "red",
    "CRITICAL": "bright_red",
}

LEVEL_WIDTH = len("CRITICAL:")


SHOW_SPEECH_FLAG = "STITY_LOG_SPEECH"

_outcome = threading.local()


class said:
    def __init__(self, text: str):
        self._text = text

    def __repr__(self) -> str:
        return repr(self._text) if env.flag(SHOW_SPEECH_FLAG) else str(self)

    def __str__(self) -> str:
        text = str(self._text)
        return text if env.flag(SHOW_SPEECH_FLAG) else f"<{len(text)} chars>"


def tell(log: logging.Logger, level: int, message: str, *args) -> bool:
    _outcome.written = False
    log.log(level, message, *args)
    return _outcome.written


def split_tag(message: str) -> tuple[str, str]:
    found = TAG.match(message)
    return ("", message) if found is None else (found.group(1), message[found.end() :])


class RecordHandler(logging.Handler):
    """Every line also lands in the run's stream, tag split off from the prose."""

    def emit(self, record: logging.LogRecord) -> None:
        tag, message = split_tag(record.getMessage())
        fields = {"level": record.levelname, "logger": record.name, "msg": message}
        if tag:
            fields["tag"] = tag
        if record.exc_info:
            fields["exc"] = self.format(record) if self.formatter else None
        try:
            stream.record("log", **fields)
        except OSError:
            return
        if stream.is_attached():
            _outcome.written = True


class ConsoleHandler(logging.Handler):
    def __init__(self, console: Console | None = None):
        super().__init__()
        self.console = console or Console(stderr=True)

    def emit(self, record: logging.LogRecord) -> None:
        tag, message = split_tag(record.getMessage())
        style = LEVEL_STYLES.get(record.levelname, "default")
        padding = " " * (LEVEL_WIDTH - len(record.levelname) - 1)
        at = stream.elapsed()
        stamp = f"[dim]{at:.3f}s[/] " if at is not None else ""
        head = f"[cyan]{escape(tag)}[/] " if tag else ""
        try:
            with self.console.capture() as line:
                self.console.print(
                    f"[{style}]{record.levelname}[/]:{padding} {stamp}{head}{escape(message)}",
                    highlight=False,
                    soft_wrap=True,
                )
            self.console.file.write(line.get())
            self.console.file.flush()
        except OSError:
            return
        _outcome.written = True


def _level(value) -> int:
    if isinstance(value, int):
        return value
    return getattr(logging, str(value).upper(), INFO)


def configure(*, console_level="INFO", show_speech: bool = False) -> None:
    """Entry points call this once, first thing.

    The console follows the level asked for; the stream is pinned at INFO, because a
    quieter console must not mean a thinner record.
    """
    if show_speech:
        os.environ[SHOW_SPEECH_FLAG] = "1"
    console = ConsoleHandler()
    console.setLevel(_level(console_level))
    to_stream = RecordHandler()
    to_stream.setLevel(STREAM_LEVEL)
    root = getLogger()
    root.setLevel(min(console.level, STREAM_LEVEL))
    root.addHandler(console)
    root.addHandler(to_stream)
    for name in NOISY_LOGGERS:
        getLogger(name).setLevel(WARNING)
