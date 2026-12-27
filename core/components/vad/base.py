from collections.abc import Iterable

from ..registry import Component, Speech

__all__ = ["Detector", "Speech"]


class Detector(Component):
    spans: list
    voiced_until: float | None = None
    voiced_windows: Iterable[tuple[float, float]] | None = None

    def start(self, **_) -> None:
        self.spans = []

    def detect(self, audio: bytes) -> Speech | None:
        raise NotImplementedError
