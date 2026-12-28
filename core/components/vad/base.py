from collections.abc import Sequence
from typing import NamedTuple

from ..registry import Component, Speech

__all__ = ["Detector", "Heard", "Speech"]


class Heard(NamedTuple):
    start: float
    end: float
    voiced: bool
    level_db: float


class Detector(Component):
    spans: list
    voiced_until: float | None = None
    heard: Sequence[Heard] | None = None

    def start(self, **_) -> None:
        self.spans = []

    def detect(self, audio: bytes) -> Speech | None:
        raise NotImplementedError
