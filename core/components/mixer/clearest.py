from collections import deque
from itertools import combinations

import numpy as np

from core.utils.audio import SAMPLING_RATE, MultiChannelAudio, to_pcm_bytes

from . import mixers
from .base import Mixer

FRAME = SAMPLING_RATE // 50
CURVE_FRAMES = 300
MOST_LAG_FRAMES = 15
COMPARE_EVERY_CHUNKS = 5
SAME_ROOM_MATCH = 0.55
OTHER_ROOM_MATCH = 0.3
TIMES_IN_A_ROW = 2
MOST_MISSING_SHARE = 0.5
SILENT_DB = -100.0
LOWEST_BACKGROUND_DB = -75.0
LOW_SHARE = 10
BACKGROUND_RISE_DB_PER_SEC = 0.5
SPEECH_OVER_BACKGROUND_DB = 9.0
PAUSE_CHUNKS = 2
HANGOVER_CHUNKS = 5
MUCH_BETTER_DB = 6.0
MUCH_BETTER_CHUNKS = 5
SMOOTHING = 0.4
FADE = SAMPLING_RATE // 100


def level_db(samples: np.ndarray) -> float:
    power = float(np.mean(np.square(samples))) if len(samples) else 0.0
    return 10 * np.log10(power) if power > 0 else SILENT_DB


def best_match(a: np.ndarray, b: np.ndarray) -> float:
    """Highest correlation of two loudness curves over the lags two phones can have.

    Moments in which a phone sent nothing are NaN and are left out.
    """
    n = min(len(a), len(b))
    a, b = a[-n:], b[-n:]
    best = 0.0
    for lag in range(-MOST_LAG_FRAMES, MOST_LAG_FRAMES + 1):
        x, y = a[max(0, lag) : n + min(0, lag)], b[max(0, -lag) : n - max(0, lag)]
        both = np.isfinite(x) & np.isfinite(y)
        if both.sum() < n * (1 - MOST_MISSING_SHARE):
            continue
        x, y = x[both], y[both]
        x, y = x - x.mean(), y - y.mean()
        scale = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
        if scale > 0:
            best = max(best, float(np.dot(x, y)) / scale)
    return best


class Phone:
    """One channel measured against its own background, since phones set their own volume."""

    def __init__(self) -> None:
        self.background: float | None = None
        self.over_now = 0.0
        self.over_background = 0.0
        self.quiet_chunks = PAUSE_CHUNKS
        self.curve: deque[float] = deque(maxlen=CURVE_FRAMES)

    def hear(self, samples: np.ndarray) -> None:
        level = level_db(samples)
        frames = samples[: len(samples) // FRAME * FRAME].reshape(-1, FRAME)
        was_cut = np.mean(frames == 0, axis=1) > MOST_MISSING_SHARE
        levels = [np.nan if cut else level_db(frame) for cut, frame in zip(was_cut, frames)]
        self.curve.extend(levels)
        if level > SILENT_DB and (self.background is None or not was_cut.any()):
            seconds = len(samples) / SAMPLING_RATE
            lowest = max(float(np.nanpercentile(levels, LOW_SHARE)) if not was_cut.all() else level, LOWEST_BACKGROUND_DB)
            risen = lowest if self.background is None else self.background + BACKGROUND_RISE_DB_PER_SEC * seconds
            self.background = min(lowest, risen)
        heard = self.background is not None and level > SILENT_DB
        self.over_now = level - self.background if heard else 0.0
        self.over_background += SMOOTHING * (self.over_now - self.over_background)
        self.quiet_chunks = 0 if self.over_now >= SPEECH_OVER_BACKGROUND_DB else self.quiet_chunks + 1

    def miss(self, samples: int) -> None:
        self.curve.extend([np.nan] * (samples // FRAME))

    @property
    def speaks(self) -> bool:
        return self.quiet_chunks == 0


@mixers.register("clearest")
class Clearest(Mixer):
    """Phones that hear the same room count once, by the clearest of them; other rooms are added.

    One channel passes through untouched.
    """

    def start(self, **_) -> None:
        self._phones: dict[str, Phone] = {}
        self._same_room: dict[tuple[str, str], bool] = {}
        self._votes: dict[tuple[str, str], int] = {}
        self._paused: set[frozenset[str]] = set()
        self._picks: dict[frozenset[str], str] = {}
        self._better: dict[frozenset[str], int] = {}
        self._gains: dict[str, float] = {}
        self._chunks = 0

    def mix(self, audio: MultiChannelAudio) -> bytes:
        if not audio.channels:
            return b""
        for channel, samples in zip(audio.channels, audio.samples):
            self._phones.setdefault(channel, Phone()).hear(samples)
        for channel in self._phones.keys() - set(audio.channels):
            self._phones[channel].miss(audio.samples.shape[1])
        if len(audio.channels) == 1:
            self._gains = {audio.channels[0]: 1.0}
            return to_pcm_bytes(audio.samples[0])
        self._chunks += 1
        if self._chunks % COMPARE_EVERY_CHUNKS == 0:
            self._compare(audio.channels)
        heard = [self._pick(group) for group in self._rooms(audio.channels)]
        active = [c for c in heard if self._phones[c].quiet_chunks <= HANGOVER_CHUNKS]
        chosen = active or [max(heard, key=lambda c: (self._gains.get(c, 0.0), self._phones[c].over_background))]
        return to_pcm_bytes(self._blend(audio, set(chosen)))

    def hears_same_room(self, channel: str, others: set[str]) -> bool:
        return any(self._same_room.get(self._pair(channel, other), False) for other in others - {channel})

    @staticmethod
    def _pair(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def _compare(self, channels: tuple[str, ...]) -> None:
        for a, b in combinations(channels, 2):
            one, two = self._phones[a], self._phones[b]
            if min(len(one.curve), len(two.curve)) < CURVE_FRAMES:
                continue
            if min(one.quiet_chunks, two.quiet_chunks) > COMPARE_EVERY_CHUNKS:
                continue
            pair = self._pair(a, b)
            together = self._same_room.get(pair, False)
            match = best_match(np.array(one.curve), np.array(two.curve))
            changes = match < OTHER_ROOM_MATCH if together else match >= SAME_ROOM_MATCH
            self._votes[pair] = self._votes.get(pair, 0) + 1 if changes else 0
            if self._votes[pair] >= TIMES_IN_A_ROW:
                self._same_room[pair], self._votes[pair] = not together, 0

    def _rooms(self, channels: tuple[str, ...]) -> list[frozenset[str]]:
        left, rooms = set(channels), []
        while left:
            room, edge = set(), {next(c for c in channels if c in left)}
            while edge:
                room |= edge
                left -= edge
                edge = {c for c in left if self.hears_same_room(c, room)}
            rooms.append(frozenset(room))
        return rooms

    def _pick(self, room: frozenset[str]) -> str:
        phones = self._phones
        current = self._picks.get(room) or max(sorted(room), key=lambda c: self._gains.get(c, 0.0))
        best = max(sorted(room), key=lambda c: phones[c].over_background)
        lead = phones[best].over_background - phones[current].over_background
        self._better[room] = self._better.get(room, 0) + 1 if lead >= MUCH_BETTER_DB else 0
        speaks = any(phones[c].speaks for c in room)
        if speaks and room in self._paused:
            current = max(sorted(room), key=lambda c: phones[c].over_now)
        elif self._better[room] >= MUCH_BETTER_CHUNKS:
            current = best
        if min(phones[c].quiet_chunks for c in room) >= PAUSE_CHUNKS:
            self._paused.add(room)
        elif speaks:
            self._paused.discard(room)
        self._picks[room] = current
        return current

    def _blend(self, audio: MultiChannelAudio, chosen: set[str]) -> np.ndarray:
        out = np.zeros(audio.samples.shape[1], dtype=np.float32)
        gains = {}
        for channel, samples in zip(audio.channels, audio.samples):
            before, after = self._gains.get(channel, 0.0), float(channel in chosen)
            gains[channel] = after
            if before == after == 0.0:
                continue
            gain = np.full(len(samples), after, dtype=np.float32)
            gain[:FADE] = np.linspace(before, after, FADE, dtype=np.float32)
            out += samples * gain
        self._gains = gains
        return out
