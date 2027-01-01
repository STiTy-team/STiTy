import importlib
import inspect
import pkgutil
from dataclasses import dataclass
from typing import Callable

from core.components.needs import Missing
from core.errors import ConfigError
from core.utils import timing


def discover(package: str) -> None:
    found = importlib.import_module(package)
    worker_only = getattr(found, "WORKER_ONLY", ())
    for module in pkgutil.iter_modules(found.__path__):
        if module.name.startswith("_") or module.name in worker_only:
            continue
        name = f"{package}.{module.name}"
        if module.ispkg:
            discover(name)
        else:
            importlib.import_module(name)


@dataclass(frozen=True)
class Record:
    @property
    def type(self) -> str:
        return type(self).__name__.lower()


@dataclass(frozen=True)
class Speech(Record):
    started_at: float
    ended_at: float
    silence_waited_out_sec: float


@dataclass(frozen=True)
class Partial(Record):
    text: str
    language: str
    seq: int
    confirmed: str = ""
    pending: str = ""
    ready_end: str = ""
    ready_end_eol: str = ""
    decode_step: int = 0
    confidence: float | None = None
    vad_silence_sec: float = 0.0
    translation: str = ""
    committed_translation: str = ""
    target_lang: str = ""
    speaker: str = ""
    mixes_languages: bool = False


@dataclass(frozen=True)
class Transcribed(Record):
    original: str
    language: str
    commit_reason: str
    decision_audio_sec: float
    committed_elapsed_sec: float
    confidence: float | None = None
    speaker: str = ""
    speaker_scores: tuple[float, ...] = ()
    singing: float | None = None


@dataclass(frozen=True)
class Translated(Record):
    original: str
    translation: str
    language: str
    target_lang: str
    commit_reason: str
    decision_audio_sec: float
    committed_elapsed_sec: float
    translated_elapsed_sec: float | None = None
    unclear: bool = False
    speaker: str = ""


@dataclass(frozen=True)
class Draft(Record):
    text: str
    translation: str
    committed_translation: str
    language: str
    target_lang: str
    decision_audio_sec: float
    committed_elapsed_sec: float
    translated_elapsed_sec: float | None = None


@dataclass(frozen=True)
class Folded(Record):
    original: str
    translation: str
    language: str
    target_lang: str
    commit_reason: str
    decision_audio_sec: float
    committed_elapsed_sec: float


class Component:
    SETTINGS: dict[str, tuple[str, Callable]] = {}

    def __init__(self, settings: dict, *, cfg):
        self.settings = settings
        self.cfg = cfg

    @classmethod
    def validate(cls, options: dict, *, kind: str) -> dict:
        unknown = sorted(set(options) - set(cls.SETTINGS))
        if unknown:
            raise ConfigError(
                f"pipeline.{kind}: {cls.NAME!r} has no setting(s) {unknown} "
                f"(it accepts: {sorted(cls.SETTINGS) or 'nothing'})"
            )
        return {
            stored: read(options[key])
            for key, (stored, read) in cls.SETTINGS.items()
            if options.get(key) is not None
        }

    @classmethod
    def needs(cls, settings: dict) -> list[Missing]:
        return []

    async def load(self) -> None:
        pass

    async def close(self) -> None:
        pass

    def start(self, **_) -> None:
        pass

    def set_languages(self, languages: list[str]) -> None:
        pass


LIFECYCLE = frozenset({"load", "close", "start", "set_languages", "validate", "needs"})
PER_CHUNK = frozenset({"detect", "hear", "transcribe"})


def _work_methods(cls: type) -> list[str]:
    for base in cls.__mro__:
        if Component in base.__bases__:
            return [
                name
                for name, value in vars(base).items()
                if not name.startswith("_")
                and name not in LIFECYCLE | PER_CHUNK
                and inspect.isfunction(value)
            ]
    return []


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._entries: dict[str, type] = {}

    def register(self, name: str) -> Callable[[type], type]:
        def deco(cls: type) -> type:
            if name in self._entries:
                raise ConfigError(
                    f"cannot register {self.kind} {name!r}: "
                    f"already taken by {self._entries[name]!r}"
                )
            cls.NAME = name
            for method in _work_methods(cls):
                setattr(cls, method, timing.measure(method)(getattr(cls, method)))
            self._entries[name] = cls
            return cls

        return deco

    def get(self, name: str) -> type:
        if name not in self._entries:
            raise ConfigError(
                f"unknown {self.kind}: {name!r} (available: {self.names() or 'none registered'})"
            )
        return self._entries[name]

    def names(self) -> list[str]:
        return sorted(self._entries)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __repr__(self) -> str:
        return f"({self.kind!r} Registry, [{self.names()}])"
