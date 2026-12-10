"""Re-listening to a stretch of audio with a fresh VAD: is there speech in it, and where?

The streaming VAD carries memory from what came before, so right after a loud sound it can still
score a quiet tail as speech, and it never re-scores a stretch once it has passed. Components that
are about to commit text for a stretch of audio, or that want only the speech in it (the audio
langid), use this to ask afresh.

    check = await speech_check.load()  # or speech_check.get() from sync code
    check.heard(audio[lo:hi])          # True when any 32 ms frame reaches SPEECH_PROB
    check.max_prob(audio[lo:hi])       # the highest frame probability, to record
    speech_check.speech_spans(audio)   # (start, end) sample ranges of speech (silero timestamps)
    speech_check.speech_only(audio)    # those ranges concatenated

One silero model is shared by every caller in the process and calls are serialized: the model
keeps state between frames and is reset at the start of each call.
"""

import asyncio
import threading

import numpy as np

from core.utils import audio as audio_mod

SR = audio_mod.SAMPLING_RATE
# A stretch counts as speech when one frame reaches this probability. Below silero's own 0.5: on
# northstar the stretches these checks rightly drop (silence, a faded sigh, text written over nothing)
# peak at 0.012-0.09, while quiet real words reach 0.25-0.5 (a soft sign-off "안녕" at 0.375). Loud
# non-speech (laughter, sighs) mostly peaks above 0.9 and is not told apart at either threshold.
SPEECH_PROB = 0.25
# silero scores 512-sample frames at 16 kHz.
FRAME_SAMPLES = 512
# speech_spans gives no spans for audio shorter than this (0.1 s).
MIN_SPAN_AUDIO = SR // 10


class SpeechCheck:
    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()

    def max_prob(self, audio: np.ndarray) -> float:
        """The highest speech probability any whole frame of `audio` gets from a VAD that starts
        with no memory. 0.0 when `audio` is shorter than one frame."""
        import torch

        best = 0.0
        with self.lock, torch.no_grad():
            self.model.reset_states()
            for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
                frame = torch.from_numpy(np.ascontiguousarray(audio[i : i + FRAME_SAMPLES]))
                best = max(best, self.model(frame, SR).item())
        return best

    def heard(self, audio: np.ndarray, threshold: float = SPEECH_PROB) -> bool:
        return self.max_prob(audio) >= threshold

    def spans(self, audio: np.ndarray) -> list[tuple[int, int]]:
        """Speech (start, end) sample ranges in `audio`, by silero's get_speech_timestamps
        (which resets the model itself). Empty for audio shorter than 0.1 s."""
        if len(audio) < MIN_SPAN_AUDIO:
            return []
        import torch
        from silero_vad import get_speech_timestamps

        with self.lock:
            found = get_speech_timestamps(torch.from_numpy(audio), self.model, sampling_rate=SR)
        return [(s["start"], s["end"]) for s in found]


_shared: SpeechCheck | None = None
_shared_lock = threading.Lock()


def get() -> SpeechCheck:
    """The process's one SpeechCheck, built on first use (blocking)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            from silero_vad import load_silero_vad

            _shared = SpeechCheck(load_silero_vad())
    return _shared


async def load() -> SpeechCheck:
    """get() without blocking the event loop while the model loads."""
    return await asyncio.to_thread(get)


def speech_spans(audio: np.ndarray) -> list[tuple[int, int]]:
    """Speech (start, end) sample ranges in `audio`."""
    return get().spans(audio)


def speech_only(audio: np.ndarray) -> np.ndarray:
    """The speech parts of `audio`, concatenated (empty when there is none)."""
    spans = speech_spans(audio)
    if not spans:
        return audio[:0]
    return np.concatenate([audio[s:e] for s, e in spans])
