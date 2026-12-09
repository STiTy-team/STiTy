"""Re-listening to a stretch of audio with a fresh VAD: is there speech in it?

The streaming VAD carries memory from what came before, so right after a loud sound it can still
score a quiet tail as speech, and it never re-scores a stretch once it has passed. Components that
are about to commit text for a stretch of audio use this to ask afresh whether anyone spoke there.

    check = await speech_check.load()
    check.heard(audio[lo:hi])          # True when any 32 ms frame reaches SPEECH_PROB
    check.max_prob(audio[lo:hi])       # the highest frame probability, to record

One silero model is shared by every caller (the cache key below) and calls are serialized: the
model keeps state between frames and is reset at the start of each call.
"""

import threading

import numpy as np

from core.utils import audio as audio_mod
from core.utils import cache

# A stretch counts as speech when one frame reaches this probability (silero's own default threshold).
SPEECH_PROB = 0.5
# silero scores 512-sample frames at 16 kHz.
FRAME_SAMPLES = 512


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
                best = max(best, self.model(frame, audio_mod.SAMPLING_RATE).item())
        return best

    def heard(self, audio: np.ndarray, threshold: float = SPEECH_PROB) -> bool:
        return self.max_prob(audio) >= threshold


async def _build() -> SpeechCheck:
    from silero_vad import load_silero_vad

    return SpeechCheck(load_silero_vad())


async def load() -> SpeechCheck:
    return await cache.load("speech-check", _build)
