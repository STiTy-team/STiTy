import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable

import numpy as np

from core.utils import clock
from core.utils.audio import SAMPLING_RATE, MultiChannelAudio, from_pcm_bytes

CHUNK_MS = 200
MAX_WAIT_MS = 200
MAX_WAITING_SEC = 30
VOICE_TAIL_SEC = 1.5
QUIET_RMS = 0.003


class ChannelBuffer:
    def __init__(self) -> None:
        self._pieces: deque[tuple[float, np.ndarray]] = deque()
        self._size = 0
        self.last_arrival = float("-inf")
        self.missed = 0

    @property
    def size(self) -> int:
        return self._size

    def push(self, samples: np.ndarray) -> None:
        self.last_arrival = clock.monotonic()
        self._pieces.append((self.last_arrival, samples))
        self._size += len(samples)

    def drop_oldest(self, n: int) -> None:
        left = n
        while left > 0:
            arrived, samples = self._pieces.popleft()
            if len(samples) > left:
                self._pieces.appendleft((arrived, samples[left:]))
            left -= min(left, len(samples))
        self._size -= n

    def arrived_at(self, n: int) -> float | None:
        if self._size < n:
            return None
        seen = 0
        for arrived, samples in self._pieces:
            seen += len(samples)
            if seen >= n:
                return arrived
        return None

    def is_quiet(self, n: int) -> bool:
        heard = np.concatenate([samples for _, samples in self._pieces])[:n]
        return float(np.sqrt(np.mean(np.square(heard)))) < QUIET_RMS

    def take(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        filled = 0
        while filled < n and self._pieces:
            arrived, samples = self._pieces.popleft()
            used = min(n - filled, len(samples))
            out[filled : filled + used] = samples[:used]
            filled += used
            if used < len(samples):
                self._pieces.appendleft((arrived, samples[used:]))
        self._size -= filled
        return out


class ConversationAudio:
    """What each client said and the recognizer has not heard yet.

    A client may have `MAX_WAITING_SEC` waiting. Past that its oldest audio is dropped, so the
    room stays with what is being said now; `on_drop` is told how many seconds went.

    Sound that comes late, after the room went on without it, catches up: it is skipped if
    `is_heard_elsewhere`, because a phone that was there at that moment carried the same words,
    and otherwise only its quiet parts are.
    """

    def __init__(self, on_drop: Callable[[float], None] = lambda _: None) -> None:
        self.on_drop = on_drop
        self.is_heard_elsewhere: Callable[[str, set[str]], bool] = lambda _channel, _others: False
        self._most_waiting = SAMPLING_RATE * MAX_WAITING_SEC
        self._chunk = SAMPLING_RATE * CHUNK_MS // 1000
        self._on_time: deque[frozenset[str]] = deque(maxlen=self._most_waiting // self._chunk + 1)
        self._max_wait = MAX_WAIT_MS / 1000
        self._buffers: dict[str, ChannelBuffer] = {}
        self._closed: set[str] = set()
        self._position = 0
        self._voice_until: dict[str, float] = {}
        self._ending = False
        self._pushed = asyncio.Event()

    @property
    def seconds(self) -> float:
        return self._position / SAMPLING_RATE

    @property
    def waiting_seconds(self) -> float:
        return max((b.size for b in self._buffers.values()), default=0) / SAMPLING_RATE

    def note_voice(self, listener_id: str, seconds: float) -> None:
        """Our own voice was sent to a listener, who hears it after what was sent before."""
        now = self.seconds + self.waiting_seconds
        self._voice_until[listener_id] = max(now, self._voice_until.get(listener_id, now)) + seconds

    def _is_over_voice(self, start: float) -> bool:
        return any(start < until + VOICE_TAIL_SEC for until in self._voice_until.values())

    def open_channel(self, channel_id: str) -> None:
        self._closed.discard(channel_id)
        self._buffers.setdefault(channel_id, ChannelBuffer())

    def close_channel(self, channel_id: str) -> None:
        if channel_id in self._buffers:
            self._closed.add(channel_id)
            self._forget_drained()
        self._pushed.set()

    def push(self, channel_id: str, pcm: bytes) -> None:
        buffer = self._buffers.get(channel_id)
        if buffer is None or channel_id in self._closed or self._ending or not pcm:
            return
        samples = len(pcm) // 2
        kept = min(samples, self._most_waiting)
        buffer.push(from_pcm_bytes(pcm[(samples - kept) * 2 : samples * 2]))
        too_many = max(0, buffer.size - self._most_waiting)
        buffer.drop_oldest(too_many)
        if dropped := samples - kept + too_many:
            self.on_drop(dropped / SAMPLING_RATE)
        self._pushed.set()

    def finish_line(self, channel_id: str, silence: bytes) -> None:
        """This silence ends the line, so catching up must not skip it as a quiet part."""
        if channel_id in self._buffers:
            self._buffers[channel_id].missed = 0
        self.push(channel_id, silence)

    def discard(self) -> None:
        for buffer in self._buffers.values():
            buffer.drop_oldest(buffer.size)
        self._forget_drained()

    def end(self) -> None:
        self._ending = True
        self._pushed.set()

    async def chunks(self) -> AsyncIterator[MultiChannelAudio]:
        while True:
            wait = self._seconds_until_due()
            if wait == 0:
                yield self._next_chunk()
                continue
            if self._ending:
                return
            self._pushed.clear()
            try:
                await asyncio.wait_for(self._pushed.wait(), timeout=wait)
            except TimeoutError:
                pass

    def _seconds_until_due(self) -> float | None:
        if not any(buffer.size for buffer in self._buffers.values()):
            return None
        if self._ending:
            return 0
        arrivals = {c: buffer.arrived_at(self._chunk) for c, buffer in self._buffers.items()}
        ready = [t for t in arrivals.values() if t is not None]
        if not ready:
            return None
        missing = [c for c, t in arrivals.items() if t is None and c not in self._closed]
        if not missing:
            return 0
        expected = max(self._buffers[c].last_arrival for c in missing) + CHUNK_MS / 1000
        return max(max(min(ready), expected) + self._max_wait - clock.monotonic(), 0)

    def _next_chunk(self) -> MultiChannelAudio:
        self._catch_up()
        channels = tuple(c for c, buffer in self._buffers.items() if buffer.size)
        self._on_time.append(
            frozenset(
                c for c in channels if self._buffers[c].size >= self._chunk > self._buffers[c].missed
            )
        )
        for buffer in self._buffers.values():
            buffer.missed += max(0, self._chunk - buffer.size)
        rows = np.stack([self._buffers[c].take(self._chunk) for c in channels])
        self._forget_drained()
        start = self.seconds
        self._position += self._chunk
        return MultiChannelAudio(channels, rows, start, over_own_voice=self._is_over_voice(start))

    def _catch_up(self) -> None:
        if len(self._buffers) < 2:
            return
        for channel, buffer in self._buffers.items():
            while buffer.missed > 0 and buffer.size >= 2 * self._chunk:
                others = self._there_when_said(buffer.missed) - {channel}
                if not self.is_heard_elsewhere(channel, others) and not buffer.is_quiet(self._chunk):
                    break
                buffer.drop_oldest(self._chunk)
                buffer.missed -= self._chunk
            if self._chunk <= buffer.size < 2 * self._chunk:
                buffer.missed = 0

    def _there_when_said(self, late: int) -> set[str]:
        """Who was heard, in time, while sound that is this late was said."""
        first = -(-late // self._chunk)
        if first > len(self._on_time):
            return set()
        moments = {first, max(1, late // self._chunk)}
        return set(frozenset.intersection(*(self._on_time[-moment] for moment in moments)))

    def _forget_drained(self) -> None:
        for channel_id in [c for c in self._closed if self._buffers[c].size == 0]:
            del self._buffers[channel_id]
            self._closed.discard(channel_id)
