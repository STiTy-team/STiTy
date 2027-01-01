import asyncio
import math
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

from core.components.tts.clauses import Clause, split_clauses
from core.components.tts.client import SubprocessTtsClient, TtsProcessError
from core.components.tts.supertonic import AVAILABLE_LANGS
from core.utils import langs, logging

from app.config import TtsSettings
from app.models.conversation import Inbox, SpeechChunk, SpeechFailed
from app.services.metrics import METRICS

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000
MAX_TEXT_LENGTH = 400
MIN_RATE, MAX_RATE = 0.7, 1.5
UNSENT_CHUNKS = 2
WATCH_SEC = 2.0
RESTART_DELAY_SEC = 1.0
MAX_RESTART_DELAY_SEC = 60.0
MAX_PREWARM_QUEUE = 4
MAX_PREWARM_CACHE = 16
PREWARM_TTL_SEC = 15.0
SPOKEN_LANGS = AVAILABLE_LANGS - {"na"}


class TtsEngine(Protocol):
    @property
    def alive(self) -> bool: ...

    def start(self) -> dict: ...

    def synthesize(self, text: str, **options) -> dict: ...

    def observe_speaker(self, speaker_id: str, pcm16_bytes: bytes) -> dict: ...

    def clear_speakers(self, speaker_id: str) -> dict: ...

    def close(self) -> None: ...


@dataclass(eq=False)
class Utterance:
    id: str
    language: str
    rate: float
    voice: str
    clauses: deque[Clause]
    asked_at: float
    turn_at: float
    unfinished: bool = False
    seq: int = 0
    dropped: bool = False


@dataclass(eq=False)
class Listener:
    inbox: Inbox
    waiting: deque[Utterance] = field(default_factory=deque)

    @property
    def can_take_more(self) -> bool:
        return bool(self.waiting) and self.inbox.unsent_background < UNSENT_CHUNKS

    def finish(self, utterance: Utterance) -> None:
        self.waiting.remove(utterance)
        self.start_turn()

    def start_turn(self) -> None:
        if self.waiting:
            self.waiting[0].turn_at = time.monotonic()


def subprocess_engine(settings: TtsSettings) -> TtsEngine:
    return SubprocessTtsClient(
        python_bin=settings.python_bin,
        timeout_sec=settings.timeout_sec,
        start_timeout_sec=settings.start_timeout_sec,
        auto_start=False,
    )


class SpeechService:
    def __init__(
        self,
        settings: TtsSettings,
        engine_factory: Callable[[TtsSettings], TtsEngine] = subprocess_engine,
        *,
        restart_delay_sec: float = RESTART_DELAY_SEC,
        watch_sec: float = WATCH_SEC,
    ):
        self._settings = settings
        self._engine_factory = engine_factory
        self._restart_delay_sec = restart_delay_sec
        self._watch_sec = watch_sec
        self._engine: TtsEngine | None = None
        self._up = False
        self._failures = 0
        self._listeners: dict[str, Listener] = {}
        self._ever_spoke: set[str] = set()
        self._turns: deque[str] = deque()
        self._references: dict[str, bytes] = {}
        self._known_voices: set[str] = set()
        self._forgotten: deque[str] = deque()
        self._prewarm_queue: deque[tuple[str, str, float, str, float, bool]] = deque()
        self._prewarm_pending: set[tuple[str, str, float, str, float, bool]] = set()
        self._cache: dict[tuple[str, str, float, str, float, bool], tuple[float, dict]] = {}
        self._wake = asyncio.Event()
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="tts")
        self._task: asyncio.Task | None = None

    @property
    def ready(self) -> bool:
        return self._up and self._engine is not None and self._engine.alive

    @property
    def matches_speakers(self) -> bool:
        return self._task is not None

    def stats(self) -> dict:
        if not self._settings.enabled:
            return {}
        return {
            "speech_ready": int(self.ready),
            "speech_queue": sum(len(listener.waiting) for listener in self._listeners.values()),
        }

    async def start(self) -> None:
        if not self._settings.enabled:
            return
        started = time.monotonic()
        try:
            self._engine = self._engine_factory(self._settings)
            await self._call(self._engine.start)
        except Exception:
            log.exception("Speech is off: the TTS process did not start")
            METRICS.inc("stity_tts_start_failed_total")
            return
        self._up = True
        self._task = asyncio.create_task(self._run(), name="speech")
        log.info("Started the voice in %.1fs", time.monotonic() - started)

    async def close(self) -> None:
        self._up = False
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._engine is not None:
            await asyncio.to_thread(self._engine.close)
        self._thread.shutdown(wait=False)

    def speak(
        self,
        participant_id: str,
        inbox: Inbox,
        *,
        utterance_id: str,
        text: str,
        language: str,
        rate: float = 1.0,
        voice: str = "",
        unfinished: bool = False,
    ) -> None:
        language = langs.norm_code(language.split("-")[0])
        listener = self._listeners.get(participant_id) or Listener(inbox)
        clauses: list[Clause] = []
        refusal = None
        if not self.ready:
            refusal = "unavailable"
        elif len(text) > MAX_TEXT_LENGTH:
            refusal = "text_too_long"
        elif language not in SPOKEN_LANGS:
            refusal = "unsupported_language"
        elif not (clauses := split_clauses(text, unfinished=unfinished)):
            refusal = "empty_text"
        elif len(listener.waiting) >= self._settings.max_queue:
            refusal = "queue_full"
        if refusal is not None:
            outcome = "dropped" if refusal == "queue_full" else "failed"
            self._refuse(inbox, utterance_id, refusal, outcome)
            return
        if participant_id not in self._listeners:
            self._listeners[participant_id] = listener
            self._turns.appendleft(participant_id)
            inbox.on_background_sent = lambda: self._chunk_sent(listener)
        self._ever_spoke.add(participant_id)
        now = time.monotonic()
        listener.waiting.append(
            Utterance(
                id=utterance_id,
                language=language,
                rate=min(MAX_RATE, max(MIN_RATE, rate)) if math.isfinite(rate) else 1.0,
                voice=voice,
                clauses=deque(clauses),
                asked_at=now,
                turn_at=now,
                unfinished=unfinished,
            )
        )
        self._wake.set()

    def _chunk_sent(self, listener: Listener) -> None:
        if listener.inbox.unsent_background == UNSENT_CHUNKS - 1:
            listener.start_turn()
        self._wake.set()

    def stop_speaking(self, participant_id: str) -> None:
        self._ever_spoke.discard(participant_id)
        listener = self._listeners.pop(participant_id, None)
        if listener is None:
            return
        self._turns.remove(participant_id)
        listener.inbox.on_background_sent = None
        listener.inbox.discard_background()
        for utterance in listener.waiting:
            utterance.dropped = True
            METRICS.inc("stity_speech_dropped_total")

    def observe(self, voice: str, pcm: bytes) -> None:
        if self.ready:
            self._references[voice] = pcm
            self._wake.set()

    def wants_prewarm(self, participant_id: str) -> bool:
        return self.ready and participant_id in self._ever_spoke

    def prewarm(
        self, *, text: str, language: str, rate: float = 1.15, voice: str = "", unfinished: bool = False
    ) -> None:
        if not self.ready or len(text) > MAX_TEXT_LENGTH:
            return
        language = langs.norm_code(language.split("-")[0])
        if language not in SPOKEN_LANGS:
            return
        clauses = split_clauses(text, unfinished=unfinished)
        if not clauses:
            return
        first = clauses[0]
        clause_unfinished = unfinished or len(clauses) > 1
        clamped = round(min(MAX_RATE, max(MIN_RATE, rate)) if math.isfinite(rate) else 1.15, 2)
        key = (first.spoken, language, clamped, voice, first.tail_sec, clause_unfinished)
        if key in self._cache or key in self._prewarm_pending:
            return
        while len(self._prewarm_queue) >= MAX_PREWARM_QUEUE:
            old = self._prewarm_queue.popleft()
            self._prewarm_pending.discard(old)
        self._prewarm_queue.append(key)
        self._prewarm_pending.add(key)
        self._wake.set()

    def forget_voices(self, voices: list[str]) -> None:
        dropped = set(voices)
        for voice in voices:
            self._references.pop(voice, None)
            self._known_voices.discard(voice)
            self._forgotten.append(voice)
        if dropped:
            self._cache = {k: v for k, v in self._cache.items() if k[3] not in dropped}
        self._wake.set()

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            try:
                if not self._engine.alive:
                    raise TtsProcessError("TTS process is gone")
                if await self._work():
                    continue
            except TtsProcessError as e:
                log.error("TTS process failed: %s", e)
                await self._recover()
                continue
            except Exception:
                log.exception("Speech work failed")
                continue
            try:
                await asyncio.wait_for(self._wake.wait(), self._watch_sec)
            except TimeoutError:
                pass

    async def _work(self) -> bool:
        if self._forgotten:
            await self._call(self._engine.clear_speakers, self._forgotten.popleft())
            return True
        new_voice = next((v for v in self._references if v not in self._known_voices), None)
        if new_voice is not None:
            await self._learn(new_voice)
            return True
        listener = self._next_listener()
        if listener is not None:
            await self._speak_clause(listener)
            return True
        if self._prewarm_queue:
            await self._synthesize_prewarm(self._prewarm_queue.popleft())
            return True
        if self._references:
            await self._learn(next(iter(self._references)))
            return True
        return False

    def _take_cached(self, key: tuple[str, str, float, str, float, bool]) -> dict | None:
        now = time.monotonic()
        stale = [k for k, (at, _) in self._cache.items() if now - at > PREWARM_TTL_SEC]
        for k in stale:
            self._cache.pop(k, None)
        hit = self._cache.pop(key, None)
        return hit[1] if hit is not None else None

    async def _synthesize_prewarm(self, key: tuple[str, str, float, str, float, bool]) -> None:
        self._prewarm_pending.discard(key)
        if key in self._cache:
            return
        spoken, language, rate, voice, tail_sec, unfinished = key
        try:
            synth_kw = {
                "lang": language,
                "speed": rate,
                "speaker_id": voice,
                "sample_rate": SAMPLE_RATE,
                "tail_sec": tail_sec,
            }
            if unfinished:
                synth_kw["unfinished"] = True
            reply = await self._call(self._engine.synthesize, spoken, **synth_kw)
        except Exception:
            return
        if not reply.get("ok") or not reply.get("pcm16_b64"):
            return
        while len(self._cache) >= MAX_PREWARM_CACHE:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = (time.monotonic(), reply)
        METRICS.inc("stity_tts_prewarm_total")

    async def _learn(self, voice: str) -> None:
        pcm = self._references.pop(voice)
        self._known_voices.add(voice)
        reply = await self._call(self._engine.observe_speaker, voice, pcm)
        if not reply.get("ok"):
            log.warning("Could not learn a speaker's voice: %s", logging.said(reply.get("error")))
            METRICS.inc("stity_speech_voice_failed_total")

    def _next_listener(self) -> Listener | None:
        for _ in range(len(self._turns)):
            participant_id = self._turns[0]
            self._turns.rotate(-1)
            listener = self._listeners[participant_id]
            if listener.can_take_more:
                return listener
        return None

    async def _speak_clause(self, listener: Listener) -> None:
        utterance = listener.waiting[0]
        if self._is_late(utterance):
            self._give_up(listener, utterance, "too_late", "dropped")
            return
        clause = utterance.clauses.popleft()
        clause_unfinished = utterance.unfinished or bool(utterance.clauses)
        key = (
            clause.spoken,
            utterance.language,
            round(utterance.rate, 2),
            utterance.voice,
            clause.tail_sec,
            clause_unfinished,
        )
        cached = self._take_cached(key)
        if cached is not None:
            METRICS.inc("stity_tts_cache_hits_total")
            self._deliver(listener, utterance, clause, cached)
            return
        started = time.monotonic()
        try:
            synth_kw = {
                "lang": utterance.language,
                "speed": utterance.rate,
                "speaker_id": utterance.voice,
                "sample_rate": SAMPLE_RATE,
                "tail_sec": clause.tail_sec,
            }
            if clause_unfinished:
                synth_kw["unfinished"] = True
            reply = await self._call(self._engine.synthesize, clause.spoken, **synth_kw)
        except Exception as e:
            if not utterance.dropped:
                reason = "engine_failed" if isinstance(e, TtsProcessError) else "synthesis_failed"
                self._give_up(listener, utterance, reason, "failed")
            raise
        self._failures = 0
        METRICS.observe_ms("tts_clause", (time.monotonic() - started) * 1000.0)
        if utterance.dropped:
            return
        if not reply.get("ok") or not reply.get("pcm16_b64"):
            log.warning("TTS refused a clause: %s", logging.said(reply.get("error") or "empty audio"))
            self._give_up(listener, utterance, "synthesis_failed", "failed")
            return
        if self._is_late(utterance):
            self._give_up(listener, utterance, "too_late", "dropped")
            return
        self._deliver(listener, utterance, clause, reply)

    def _deliver(
        self, listener: Listener, utterance: Utterance, clause: Clause, reply: dict
    ) -> None:
        if utterance.seq == 0:
            METRICS.observe_ms(
                "tts_first_chunk", (time.monotonic() - utterance.asked_at) * 1000.0
            )
            if utterance.voice and not reply.get("matched"):
                METRICS.inc("stity_speech_default_voice_total")
        last = not utterance.clauses
        listener.inbox.put_background(
            SpeechChunk(
                utterance_id=utterance.id,
                seq=utterance.seq,
                last=last,
                text=clause.text,
                sample_rate=reply["sample_rate"],
                audio=reply["pcm16_b64"],
                voice=reply.get("voice_id") or "",
                matched=bool(reply.get("matched")),
                fallback=reply.get("fallback") or "",
                sample_sec=reply.get("sample_sec") or 0.0,
            )
        )
        utterance.seq += 1
        if last:
            listener.finish(utterance)
            METRICS.inc("stity_speech_synthesized_total")

    def _is_late(self, utterance: Utterance) -> bool:
        limit = self._settings.max_wait_ms
        waited = (time.monotonic() - utterance.turn_at) * 1000.0
        return limit > 0 and utterance.seq == 0 and waited > limit

    def _give_up(
        self, listener: Listener, utterance: Utterance, reason: str, outcome: str
    ) -> None:
        listener.finish(utterance)
        listener.inbox.discard_background(lambda chunk: chunk.utterance_id == utterance.id)
        self._refuse(listener.inbox, utterance.id, reason, outcome)

    def _refuse(self, inbox: Inbox, utterance_id: str, reason: str, outcome: str) -> None:
        METRICS.inc(f"stity_speech_{outcome}_total")
        inbox.put(SpeechFailed(utterance_id, reason))

    async def _recover(self) -> None:
        self._up = False
        for listener in self._listeners.values():
            for utterance in list(listener.waiting):
                self._give_up(listener, utterance, "engine_failed", "failed")
        self._references.clear()
        self._known_voices.clear()
        self._forgotten.clear()
        self._prewarm_queue.clear()
        self._prewarm_pending.clear()
        self._cache.clear()
        while True:
            delay = min(MAX_RESTART_DELAY_SEC, self._restart_delay_sec * 2 ** min(self._failures, 10))
            self._failures += 1
            log.warning("Restarting the TTS process in %.1fs", delay)
            await asyncio.sleep(delay)
            METRICS.inc("stity_tts_restarts_total")
            try:
                await self._call(self._engine.start)
            except Exception as e:
                log.error("TTS process did not restart: %s", e)
                continue
            self._up = True
            log.info("Restarted the TTS process")
            return

    async def _call(self, work: Callable, *args, **options) -> dict:
        return await asyncio.get_running_loop().run_in_executor(
            self._thread, lambda: work(*args, **options)
        )
