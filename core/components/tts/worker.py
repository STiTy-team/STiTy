import asyncio
from collections import deque
from dataclasses import dataclass
import threading

import numpy as np

from .base import SynthesisResult, TtsBackend, crossfade_stitch
from .voice_profile import EphemeralVoiceBuffer, SpeakerAcousticProfile, extract_voice_profile

BACKLOG_RATE_LADDER = (1.0, 1.1, 1.2, 1.3)


def backlog_speed(queued_items: int) -> float:
    idx = max(0, min(queued_items, len(BACKLOG_RATE_LADDER) - 1))
    return BACKLOG_RATE_LADDER[idx]


@dataclass(frozen=True)
class TtsJob:
    utterance_id: str
    text: str
    lang: str
    speaker_id: str = ""
    speed: float | None = None


class CpuTtsWorker:
    def __init__(
        self,
        backend: TtsBackend,
        *,
        max_queue: int = 6,
        use_voice_cloning: bool = False,
        crossfade_ms: float = 15.0,
    ):
        self.backend = backend
        self.max_queue = max(1, int(max_queue))
        self.use_voice_cloning = bool(use_voice_cloning)
        self.crossfade_ms = float(crossfade_ms)
        self.voice_buffer = EphemeralVoiceBuffer()
        self._profiles: dict[str, SpeakerAcousticProfile] = {}
        self._lock = threading.Lock()
        self._generation = 0
        self._queue: deque[TtsJob] = deque()
        self._prefetch_cache: dict[tuple[str, str], SynthesisResult] = {}

    def observe_speaker_audio(self, speaker_id: str, audio: np.ndarray, sample_rate: int = 16000) -> None:
        if not speaker_id or audio.size == 0:
            return
        self.voice_buffer.push(speaker_id, audio)
        clip = self.voice_buffer.get_clip(speaker_id, min_sec=1.0)
        if clip is not None:
            prof = extract_voice_profile(clip, sample_rate=sample_rate)
            with self._lock:
                self._profiles[speaker_id] = prof

    def enqueue(self, job: TtsJob) -> int:
        with self._lock:
            self._queue.append(job)
            while len(self._queue) > self.max_queue:
                self._queue.popleft()
            return self._generation

    def cancel_all(self) -> int:
        with self._lock:
            self._generation += 1
            self._queue.clear()
            self._prefetch_cache.clear()
            return self._generation

    def _run_job(self, job: TtsJob, speed: float) -> SynthesisResult:
        with self._lock:
            prof = self._profiles.get(job.speaker_id)
        ref_clip = self.voice_buffer.get_clip(job.speaker_id, min_sec=2.0) if self.use_voice_cloning else None
        return self.backend.synthesize(
            job.text,
            lang=job.lang,
            speed=speed,
            profile=prof,
            ref_audio=ref_clip,
            ref_sr=self.voice_buffer.sample_rate,
            speaker_id=job.speaker_id,
        )

    def prefetch_sync(self, text: str, lang: str, speaker_id: str = "") -> SynthesisResult | None:
        key = (text.strip(), (lang or "en").lower())
        if not key[0]:
            return None
        with self._lock:
            cached = self._prefetch_cache.get(key)
            if cached is not None:
                return cached
        res = self._run_job(TtsJob("prefetch", key[0], key[1], speaker_id), speed=1.0)
        with self._lock:
            if len(self._prefetch_cache) >= 8:
                self._prefetch_cache.pop(next(iter(self._prefetch_cache)))
            self._prefetch_cache[key] = res
        return res

    async def synthesize_next(self) -> tuple[TtsJob, SynthesisResult] | None:
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()
            gen = self._generation
            qlen = len(self._queue)
            key = (job.text.strip(), (job.lang or "en").lower())
            cached = self._prefetch_cache.pop(key, None)
        speed = job.speed if job.speed is not None else backlog_speed(qlen)
        res = cached if cached is not None else await asyncio.to_thread(self._run_job, job, speed)
        with self._lock:
            if gen != self._generation:
                return None
        return job, res

    def stitch_clauses(self, results: list[SynthesisResult]) -> tuple[np.ndarray, int]:
        if not results:
            return np.zeros(0, dtype=np.float32), 22050
        sr = results[0].sample_rate
        return crossfade_stitch([r.audio for r in results], sample_rate=sr, crossfade_ms=self.crossfade_ms), sr

    def close(self) -> None:
        self.cancel_all()
        self.voice_buffer.clear()
        self.backend.close()
