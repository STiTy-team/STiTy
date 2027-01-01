import math
import re
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

RATE = 8000
BAND_HZ = (300.0, 3400.0)
FRAME_SEC = 0.02
ROOM_TAIL_SEC = 0.25
MIN_LINE_SEC = 0.2
STRETCH_LETTERS = 12
NON_WORD_RE = re.compile(r"[\W_]+")


@dataclass(frozen=True)
class EchoDecision:
    is_echo: bool
    reason: str
    audio_match: float = 0.0
    covered: float = 0.0
    text_match: float = 0.0
    spoken_text: str = ""
    speaker: str = ""


@dataclass(frozen=True)
class SpokenUtterance:
    text: str
    speaker: str
    audio: np.ndarray
    sent_sec: float
    expected_end_sec: float
    key: tuple = ()

    @property
    def seconds(self) -> float:
        return self.audio.size / RATE


def _next_smooth(k: int) -> int:
    n = max(1, int(k))
    while True:
        r = n
        for p in (2, 3, 5, 7):
            while r % p == 0:
                r //= p
        if r == 1:
            return n
        n += 1


def to_rate(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sample_rate == RATE or x.size == 0:
        return x
    size = max(1, round(x.size * RATE / sample_rate))
    g = math.gcd(sample_rate, RATE)
    step_in, step_out = sample_rate // g, RATE // g
    k = _next_smooth((x.size + step_in - 1) // step_in)
    pad_in, pad_out = k * step_in, k * step_out
    if pad_in > x.size:
        x_pad = np.zeros(pad_in, dtype=np.float32)
        x_pad[: x.size] = x
    else:
        x_pad = x
    spectrum = np.fft.rfft(x_pad)
    kept = np.zeros(pad_out // 2 + 1, dtype=spectrum.dtype)
    n = min(kept.size, spectrum.size)
    kept[:n] = spectrum[:n]
    out = np.fft.irfft(kept, pad_out)[:size] * (pad_out / pad_in)
    return out.astype(np.float32, copy=False)


def play_faster(audio: np.ndarray, step_sec: float, starts_sec: list[float], end_sec: float) -> np.ndarray:
    """What a client played when it left out parts: `step_sec` from each start, and the rest up to `end_sec`."""
    step = round(step_sec * RATE)
    starts = [round(s * RATE) for s in starts_sec]
    return np.concatenate([*(audio[s : s + step] for s in starts), audio[starts[-1] + step : round(end_sec * RATE)]])


def letters_of(text: str) -> str:
    return NON_WORD_RE.sub("", (text or "").lower())


def heard_in(heard: str, spoken: str) -> float:
    """Share of `heard` found, in order and in one stretch, somewhere inside `spoken`."""
    if not heard or not spoken:
        return 0.0
    target = np.frombuffer(spoken.encode("utf-32-le"), dtype=np.uint32)
    steps = np.arange(target.size + 1)
    row = np.zeros(target.size + 1, dtype=np.int64)
    for i, ch in enumerate(np.frombuffer(heard.encode("utf-32-le"), dtype=np.uint32), 1):
        best = np.minimum(row[:-1] + (target != ch), row[1:] + 1)
        row = np.minimum.accumulate(np.concatenate(([i], best)) - steps) + steps
    return max(0.0, 1.0 - float(row.min()) / len(heard))


def least_heard_stretch(heard: str, spoken: str) -> float:
    """`heard_in` of the worst stretch, so a few words of someone else show up inside a long echo."""
    if len(heard) <= STRETCH_LETTERS:
        return heard_in(heard, spoken)
    last = len(heard) - STRETCH_LETTERS
    starts = {*range(0, last, STRETCH_LETTERS // 4), last}
    return min(heard_in(heard[i : i + STRETCH_LETTERS], spoken) for i in starts)


def _place_with_fft(
    line_size: int,
    line_fft: np.ndarray,
    size: int,
    band_lo: int,
    band_hi: int,
    spoken: np.ndarray,
    earliest: int,
    latest: int,
) -> tuple[float, int]:
    starts = np.arange(max(earliest, 1 - spoken.size), min(latest, line_size - 1) + 1)
    if starts.size == 0:
        return 0.0, 0
    cross = np.zeros(line_fft.size, dtype=np.complex64)
    prod = line_fft[band_lo:band_hi] * np.conj(np.fft.rfft(spoken, size).astype(np.complex64)[band_lo:band_hi])
    cross[band_lo:band_hi] = prod / (np.abs(prod) + np.float32(1e-12))
    peaks = np.abs(np.fft.irfft(cross, size))
    noise = float(np.sqrt(np.mean(peaks * peaks)))
    if noise <= 0.0:
        return 0.0, 0
    values = peaks[starts % size]
    at = int(np.argmax(values))
    return float(values[at]) / noise, int(starts[at])


def place(line: np.ndarray, spoken: np.ndarray, earliest: int, latest: int) -> tuple[float, int]:
    """How strongly `spoken` is heard in `line`, and at which sample of `line` it starts."""
    size = 1 << int(line.size + spoken.size).bit_length()
    line_fft = np.fft.rfft(line, size).astype(np.complex64)
    band_lo = int(math.ceil(BAND_HZ[0] * size / RATE))
    band_hi = int(math.floor(BAND_HZ[1] * size / RATE)) + 1
    return _place_with_fft(line.size, line_fft, size, band_lo, band_hi, spoken, earliest, latest)


def pick_non_echo_track(
    tracks: list[np.ndarray],
    ref_audios: list[np.ndarray],
    sample_rate: int = 16000,
    *,
    min_echo_match: float = 15.0,
    max_clean_match: float = 18.0,
    min_ratio_db: float = -18.0,
) -> tuple[np.ndarray | None, float, float]:
    if len(tracks) < 2 or not ref_audios:
        return None, 0.0, 0.0
    refs = [np.asarray(r, dtype=np.float32).reshape(-1) for r in ref_audios if np.asarray(r).size >= 800]
    if not refs:
        return None, 0.0, 0.0
    strengths = []
    for track in tracks:
        t8 = to_rate(track, sample_rate)
        if t8.size < 1600:
            strengths.append(0.0)
            continue
        best = max(place(t8, ref, -RATE, t8.size)[0] for ref in refs)
        strengths.append(float(best))
    echo_idx = int(np.argmax(strengths))
    clean_idx = int(np.argmin(strengths))
    if echo_idx == clean_idx:
        return None, 0.0, 0.0
    echo_s, clean_s = strengths[echo_idx], strengths[clean_idx]
    echo_rms = float(np.sqrt(np.mean(np.square(tracks[echo_idx])))) if tracks[echo_idx].size else 0.0
    clean_rms = float(np.sqrt(np.mean(np.square(tracks[clean_idx])))) if tracks[clean_idx].size else 0.0
    ratio_db = 20.0 * math.log10((clean_rms + 1e-9) / (echo_rms + 1e-9))
    if echo_s < min_echo_match or clean_s >= max_clean_match or ratio_db < min_ratio_db:
        return None, echo_s, clean_s
    return tracks[clean_idx], echo_s, clean_s


def speech_frames(x: np.ndarray) -> np.ndarray:
    step = int(FRAME_SEC * RATE)
    n = x.size // step
    if n == 0:
        return np.zeros(0, dtype=bool)
    power = np.mean(x[: n * step].reshape(n, step) ** 2, axis=1)
    floor, top = np.percentile(power, 10), np.percentile(power, 95)
    return power > max(4.0 * floor, 0.01 * top, 1e-7) if top > 4.0 * floor else power > 1e-7


def frames_covered(count: int, placed: list[tuple[np.ndarray, int]]) -> np.ndarray:
    """Which frames of the line fall where our own speech, or its echo in the room, was sounding."""
    step = int(FRAME_SEC * RATE)
    covered = np.zeros(count, dtype=bool)
    tail = int(ROOM_TAIL_SEC / FRAME_SEC)
    for spoken, start in placed:
        for frame in np.flatnonzero(speech_frames(spoken)):
            at = round(start / step) + int(frame)
            covered[max(0, at - 1) : max(0, at + tail + 1)] = True
    return covered


class EchoDetector:
    """Recognises a line that is our own synthesized speech, heard back through the microphone.

    A line is dropped only when three things hold at once: the audio we sent is in it, that audio
    accounts for most of the time somebody speaks, and no stretch of words is foreign to what we sent. Any doubt
    keeps the line, because losing a person's words is worse than one repeated translation.
    """

    def __init__(
        self,
        *,
        min_audio_match: float = 20.0,
        min_covered: float = 0.55,
        min_text_match: float = 0.5,
        max_delay_sec: float = 5.0,
        max_utterances: int = 32,
    ):
        self.min_audio_match = float(min_audio_match)
        self.min_covered = float(min_covered)
        self.min_text_match = float(min_text_match)
        self.max_delay_sec = float(max_delay_sec)
        self._spoken: deque[SpokenUtterance] = deque(maxlen=max(1, int(max_utterances)))

    def note_spoken(
        self,
        text: str,
        audio: np.ndarray,
        sample_rate: int,
        at_sec: float,
        speaker: str = "",
        key: tuple = (),
    ) -> None:
        """`at_sec`: position of the microphone stream when this audio was handed to the client."""
        samples = to_rate(audio, sample_rate)
        if samples.size == 0:
            return
        begins = max(float(at_sec), self._spoken[-1].expected_end_sec if self._spoken else 0.0)
        self._spoken.append(
            SpokenUtterance(text, speaker, samples, float(at_sec), begins + samples.size / RATE, key)
        )

    def note_played_faster(
        self, key: tuple, step_sec: float, starts_sec: list[float], end_sec: float
    ) -> None:
        for i, spoken in enumerate(self._spoken):
            kept = round(step_sec * RATE) * len(starts_sec)
            if key and spoken.key == key and 0 < kept <= spoken.audio.size:
                audio = play_faster(spoken.audio, step_sec, starts_sec, end_sec)
                self._spoken[i] = replace(spoken, audio=audio)

    def is_echo(
        self,
        line_text: str,
        line_audio: np.ndarray,
        start_sec: float,
        end_sec: float,
        sample_rate: int = 16000,
    ) -> EchoDecision:
        """`line_audio` begins at `start_sec`. Safe to call from a worker thread."""
        candidates = [
            u
            for u in list(self._spoken)
            if u.sent_sec <= end_sec and u.expected_end_sec + self.max_delay_sec >= start_sec
        ]
        if not candidates:
            return EchoDecision(False, "nothing_spoken")
        line = to_rate(line_audio, sample_rate)
        if line.size < MIN_LINE_SEC * RATE:
            return EchoDecision(False, "too_short")

        strongest, best, placed = 0.0, candidates[-1], []
        max_spoken = max(u.audio.size for u in candidates)
        fft_size = 1 << int(line.size + max_spoken).bit_length()
        line_fft = np.fft.rfft(line, fft_size).astype(np.complex64)
        band_lo = int(math.ceil(BAND_HZ[0] * fft_size / RATE))
        band_hi = int(math.floor(BAND_HZ[1] * fft_size / RATE)) + 1
        for spoken in candidates:
            earliest = int((spoken.sent_sec - start_sec) * RATE)
            latest = int((spoken.expected_end_sec - spoken.seconds + self.max_delay_sec - start_sec) * RATE)
            strength, start = _place_with_fft(
                line.size, line_fft, fft_size, band_lo, band_hi, spoken.audio, earliest, latest
            )
            if strength > strongest:
                strongest, best = strength, spoken
            if strength >= self.min_audio_match:
                placed.append((spoken.audio, start))
        strongest = round(strongest, 1)
        if not placed:
            return EchoDecision(False, "not_our_audio", strongest)

        speaking = speech_frames(line)
        covered = frames_covered(speaking.size, placed)
        share = round(float(np.mean(covered[speaking])) if speaking.any() else 0.0, 3)
        words = round(
            least_heard_stretch(letters_of(line_text), letters_of(" ".join(u.text for u in candidates))), 3
        )
        if share < self.min_covered:
            reason = "someone_else_speaks"
        elif words < self.min_text_match:
            reason = "other_words"
        else:
            reason = "echo"
        return EchoDecision(reason == "echo", reason, strongest, share, words, best.text, best.speaker)

    def matching_references(self, start_sec: float, end_sec: float) -> tuple[list[np.ndarray], str]:
        candidates = [
            u
            for u in list(self._spoken)
            if u.sent_sec <= end_sec and u.expected_end_sec + self.max_delay_sec >= start_sec
        ]
        return [u.audio for u in candidates], " ".join(u.text for u in candidates)

    def clear(self) -> None:
        self._spoken.clear()
