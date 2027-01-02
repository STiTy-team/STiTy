import asyncio
import base64
import json
import re
import struct
import tempfile
from collections import Counter, deque
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median

import numpy as np

from core.errors import ConfigError, ProcessError
from core.utils import audio as audio_mod
from core.utils import cache, langs, logging, timing, turns
from core.utils.process import ManagedProcess, uv_command

from .. import transcribers
from ... import needs
from ...overlap.powerset import DEFAULT_OVERLAP_MODEL, OVERLAP_MODEL_URL
from ...registry import Partial, Speech, Transcribed
from ...singing import detector as singing
from ...telemetry.acoustic import AcousticTelemetryBus, vad_gated_quiet_level
from ..base import Transcriber
from .speaker import DEFAULT_SPEAKER_MODEL, MATCH_LIKENESS, SPEAKER_MODEL_URL

log = logging.getLogger(__name__)

WORKER_PROJECT = Path(__file__).parent
DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
DEFAULT_PORT = 8767
DOWNLOAD_GB = {"CohereLabs/cohere-transcribe-2.0": 4.3}
ENVIRONMENT_SIZE = "5.6 GB on disk"
GPU_ONLY_QUANTS = ("fast_bf16", "fast_fp8", "4bit", "8bit")
HOST = "127.0.0.1"
WORKER_NAME = "cohere-worker"
REPLY_TIMEOUT_SEC = 30.0
REPLAY_MAX_SEC = 30.0
REPLAY_TAIL_SEC = 2.0
HEARD_KEPT_SEC = 30.0
SAID_WORDS_KEPT = 8
MAX_MISHEARD_AT_END = 2
MIN_NEWCOMER_WORDS = 2
WORD_TIME_SLACK_SEC = 0.2
MAX_UNVOICED_LINE_SEC = 1.5
UNVOICED_QUIETER_DB = 9.0
LINE_LEVELS_KEPT = 8
OWN_VOICE_CHUNKS_KEPT = 1024
MIN_LINE_LEVELS = 3
HELD_WORDS = 3
LOUD_SHARE = 0.2
WORKER_LOG = Path(tempfile.gettempdir()) / f"{WORKER_NAME}.log"
STREAMING_LANGUAGES = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ko", "nl", "pl", "pt", "vi"}
)
OPEN_LANGUAGES = sorted(STREAMING_LANGUAGES | {"ja", "zh"})
POLICY_DEFAULTS = {
    "hop_sec": 1.0,
    "poll_sec": 0.1,
    "window_sec": 20.0,
    "keep_sec": 6.0,
    "agreement": 2,
    "endpoint_silence_sec": 0.6,
}
CONNECT_TIMEOUT_SEC = 5.0
HEADER = struct.Struct(">cI")
_starting: dict[int, asyncio.Task] = {}
SENTENCE_END = re.compile(rf"(?:{turns.FULL_STOP}|[?!。？！])$")
CLAUSE_PUNCT = re.compile(r"[,;:]$")
KO_CLAUSE_END = re.compile(
    r"(?:는데|거든요|잖아요|니까|해서|지만|면서|다가|거든|잖아|래서|라서|거나|고서)[,;:]*$"
)
EN_CLAUSE_LEAD = frozenset({"because", "although", "whereas", "while", "which", "however"})
FILLER_COMMA_WORDS = frozenset(
    {
        "so", "well", "uh", "um", "like", "okay", "ok", "yeah", "yes", "right",
        "know", "mean", "어", "아", "음", "그", "뭐", "이제", "근데", "약간",
    }
)


def find_clause_cut(words: list[str], min_words: int) -> int:
    if min_words <= 0 or len(words) < min_words:
        return 0
    best = 0
    for i, word in enumerate(words):
        cut = i + 1
        stem = word.lower().strip(",;:")
        if cut >= min_words and (
            KO_CLAUSE_END.search(word)
            or (CLAUSE_PUNCT.search(word) and stem not in FILLER_COMMA_WORDS)
        ):
            best = cut
        if i >= min_words and stem in EN_CLAUSE_LEAD:
            best = max(best, i)
    return best


MAX_WORDS_AFTER_CONNECTIVE = 4


def find_unmarked_end(words: list[str], min_words: int) -> int:
    for cut in range(1, len(words)):
        if turns.ends_korean_sentence(words[cut - 1], words[cut]) and turns.word_count(" ".join(words[:cut])) >= min_words:
            return cut
    return 0


def find_run_on_cut(words: list[str], max_words: int, at_connectives: bool = False) -> int:
    length = turns.word_count(" ".join(words))
    if max_words <= 0 or length < max_words:
        return 0
    ends_clause = [lambda i: turns.CLAUSE_END.search(words[i - 1])]
    if at_connectives:
        first = 1 if length >= 2 * max_words else len(words) - MAX_WORDS_AFTER_CONNECTIVE
        ends_clause.append(lambda i: i >= first and turns.joins_korean_clauses(words[i - 1], words[i]))
    for is_end in ends_clause:
        for cut in range(len(words) - 1, 0, -1):
            if is_end(cut) and turns.word_count(" ".join(words[:cut])) >= max_words / 2:
                return cut
    return len(words) if length >= 2 * max_words else 0


def mean_score(scores: list) -> tuple[float, int]:
    logprob, tokens = sum(s[0] for s in scores), sum(s[1] for s in scores)
    return (logprob / tokens, 1) if tokens else (0.0, 0)


def split_clauses(words: list[str], scores: list, spans: list) -> tuple[list[str], list, list]:
    parts, part_scores, part_spans = [], [], []
    for word, score, span in zip(words, scores, spans):
        for part in turns.clauses_in(word):
            share = len(part) / len(word)
            parts.append(part)
            part_scores.append(score if part == word else (score[0] * share, score[1] * share))
            part_spans.append(span)
    return parts, part_scores, part_spans


def seconds(n: float) -> int:
    return int(n * audio_mod.SAMPLING_RATE) * 2


def bare(words: list[str]) -> list[str]:
    return [re.sub(r"[^\w]", "", word.lower()) for word in words]


def count_already_said(said: list[str], heard: list[str]) -> int:
    blocks = SequenceMatcher(None, bare(said), bare(heard), autojunk=False).get_matching_blocks()
    ends = [(b.b + b.size, len(said) - b.a - b.size) for b in blocks if b.size]
    return max((min(end + left, len(heard)) for end, left in ends if left <= MAX_MISHEARD_AT_END), default=0)


def loud_level(windows: list) -> float:
    levels = sorted((w.level_db for w in windows), reverse=True)
    return levels[int(len(levels) * LOUD_SHARE)]


def confidence(scores: list) -> float | None:
    logprob, tokens = mean_score(scores)
    return round(logprob, 3) if tokens else None


def dominant_language(word_languages: list[str], fallback: str) -> str:
    counts = Counter(lang for lang in word_languages if lang)
    if not counts:
        return fallback
    last = {lang: i for i, lang in enumerate(word_languages)}
    return max(counts, key=lambda lang: (counts[lang], last[lang]))


def written_in_several(text: str, languages: list[str]) -> bool:
    return sum(langs.alphabet_ratio(text, lang) > 0 for lang in languages) > 1


def commit_language(
    text: str,
    word_languages: list[str],
    configured: list[str],
    fallback: str,
    *,
    script_guard: bool = False,
) -> str:
    if script_guard and configured and any(c.isalpha() for c in text):
        ratios = {lang: langs.alphabet_ratio(text, lang) for lang in configured}
        present = [lang for lang, ratio in ratios.items() if ratio > 0]
        if len(present) == 1:
            return present[0]
        if len(present) != 1:
            return ""
    if written_in_several(text, configured):
        return ""
    return dominant_language(word_languages, fallback)


@transcribers.register("cohere")
class CohereTranscriber(Transcriber):
    SETTINGS = {
        "model": ("model", str),
        "device": ("device", str),
        "quant": ("quant", str),
        "port": ("port", int),
        "startup_timeout_sec": ("startup_timeout_sec", float),
        "hop_sec": ("hop_sec", float),
        "poll_sec": ("poll_sec", float),
        "window_sec": ("window_sec", float),
        "keep_sec": ("keep_sec", float),
        "agreement": ("agreement", int),
        "endpoint_silence_sec": ("endpoint_silence_sec", float),
        "detect_language": ("detect_language", bool),
        "language_tail_sec": ("language_tail_sec", float),
        "min_commit_words": ("min_commit_words", int),
        "clause_commit_min_words": ("clause_commit_min_words", int),
        "max_commit_words": ("max_commit_words", int),
        "cut_at_connectives": ("cut_at_connectives", bool),
        "cut_at_unmarked_ends": ("cut_at_unmarked_ends", bool),
        "cut_at_language_turns": ("cut_at_language_turns", bool),
        "script_language_guard": ("script_language_guard", bool),
        "partial_language_from_text": ("partial_language_from_text", bool),
        "num_beams": ("num_beams", int),
        "split_language_turns": ("split_language_turns", bool),
        "open_languages": ("open_languages", bool),
        "escape_loops": ("escape_loops", bool),
        "recover_gap_sec": ("recover_gap_sec", float),
        "rehear_confidence": ("rehear_confidence", float),
        "sure_end_confidence": ("sure_end_confidence", float),
        "sure_end_margin": ("sure_end_margin", float),
        "sure_mid_margin": ("sure_mid_margin", float),
        "eol_edge_sec": ("eol_edge_sec", float),
        "speculative_decode": ("speculative_decode", bool),
        "early_speak": ("early_speak", bool),
        "speaker_diarization": ("speaker_diarization", bool),
        "speaker_lang_prior": ("speaker_lang_prior", float),
        "speaker_match_threshold": ("speaker_match_threshold", float),
        "overlap_detection": ("overlap_detection", bool),
        "overlap_recovery": ("overlap_recovery", bool),
        "quiet_leveling": ("quiet_leveling", bool),
        "min_voiced_sec": ("min_voiced_sec", float),
    }

    reader = None
    writer = None
    heard_language = ""
    latin_language = ""
    current_speaker = ""
    speaker_scores: tuple[float, ...] = ()

    @classmethod
    def validate(cls, options: dict, *, kind: str = "transcription") -> dict:
        out = super().validate(options, kind=kind)
        out.setdefault("model", DEFAULT_MODEL)
        out.setdefault("port", DEFAULT_PORT)
        out.setdefault("detect_language", False)
        out.setdefault("language_tail_sec", 0.0)
        out.setdefault("min_commit_words", 0)
        out.setdefault("clause_commit_min_words", 0)
        out.setdefault("max_commit_words", 0)
        out.setdefault("cut_at_connectives", False)
        out.setdefault("cut_at_unmarked_ends", False)
        out.setdefault("cut_at_language_turns", False)
        out.setdefault("script_language_guard", False)
        out.setdefault("partial_language_from_text", False)
        out.setdefault("num_beams", 1)
        out.setdefault("split_language_turns", False)
        out.setdefault("open_languages", False)
        out.setdefault("escape_loops", False)
        out.setdefault("recover_gap_sec", 0.0)
        out.setdefault("rehear_confidence", None)
        out.setdefault("sure_end_confidence", None)
        out.setdefault("sure_end_margin", None)
        out.setdefault("sure_mid_margin", None)
        out.setdefault("eol_edge_sec", 0.0)
        out.setdefault("speculative_decode", False)
        out.setdefault("early_speak", False)
        out.setdefault("speaker_diarization", False)
        out.setdefault("speaker_lang_prior", 0.0)
        out.setdefault("speaker_match_threshold", MATCH_LIKENESS)
        out.setdefault("overlap_detection", False)
        out.setdefault("overlap_recovery", False)
        out.setdefault("quiet_leveling", False)
        out.setdefault("min_voiced_sec", 0.0)
        for key, value in POLICY_DEFAULTS.items():
            out.setdefault(key, value)
        return out

    @classmethod
    def needs(cls, settings: dict) -> list[needs.Missing]:
        name = "The recognizer"
        model, device = settings["model"], settings.get("device") or ""
        missing = needs.uv(name) + needs.environment(WORKER_PROJECT, name, ENVIRONMENT_SIZE)
        missing += needs.hub_model(model, name, DOWNLOAD_GB.get(model))
        if device.startswith("cuda") or (not device and settings.get("quant") in GPU_ONLY_QUANTS):
            missing += needs.gpu(name)
        if settings["speaker_diarization"] or settings["speaker_lang_prior"] > 0:
            missing += needs.file(
                DEFAULT_SPEAKER_MODEL,
                "Lines would have no speaker labels, and the recognizer could not use who is "
                "speaking to tell the language.",
                f"curl -L --create-dirs -o {DEFAULT_SPEAKER_MODEL} {SPEAKER_MODEL_URL}",
            )
        missing += needs.file(
            singing.SINGING_MODEL,
            "Songs playing nearby would be shown and spoken as if a guest had said them.",
            f"curl -L --create-dirs -o {singing.SINGING_MODEL} {singing.SINGING_MODEL_URL}",
        )
        if settings["overlap_detection"] or settings["overlap_recovery"]:
            folder = DEFAULT_OVERLAP_MODEL.parent.parent
            missing += needs.file(
                DEFAULT_OVERLAP_MODEL,
                "The recognizer fails on every line without it, because overlap_detection is on.",
                f"mkdir -p {folder} && curl -L {OVERLAP_MODEL_URL} | tar xj -C {folder}",
                needs.Level.STOP,
            )
        return missing

    async def load(self) -> None:
        kw = self.settings
        await asyncio.to_thread(singing.detector.load)
        await cache.load(
            ("cohere-worker", kw["port"], kw["model"], kw.get("quant") or "none"),
            self._start_shared_worker,
        )
        try:
            self.reader, self.writer, hello = await self._connect()
        except OSError:
            await self._start_shared_worker()
            self.reader, self.writer, hello = await self._connect()
        log.info("[LOAD] cohere transcription %s on %s", hello["model"], hello["device"])

    async def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def start(self, languages: list[str] | None = None, vad=None, **_) -> None:
        self._vad = vad
        codes = [code for code in map(langs.norm_code, languages or ()) if code]
        self.home_languages = codes
        self.met_languages = set(codes)
        self.dropped_languages: set[str] = set()
        self._listen_for(codes)
        self.heard_language = self.language
        self.latin_language = ""
        self.current_speaker = ""
        self.speaker_scores = ()
        self._reset_speakers = True
        self.streaming = False
        self.confirmed = ""
        self.confirmed_languages: list[str] = []
        self.confirmed_speakers: list[str] = []
        self.confirmed_scores: list[tuple[float, int]] = []
        self.confirmed_spans: list[tuple[float, float] | None] = []
        self.stream_began = 0.0
        self.line_ended_at = 0.0
        self.line_levels: deque[float] = deque(maxlen=LINE_LEVELS_KEPT)
        self.own_voice: deque[tuple[float, float]] = deque(maxlen=OWN_VOICE_CHUNKS_KEPT)
        self.lines_dropped = 0
        self.pending = ""
        self.ready_end = ""
        self.ready_end_eol = ""
        self.decode_step = 0
        self.fed_samples = 0
        self.unsettled = b""
        self.heard = b""
        self.line_audio: dict[int, np.ndarray] = {}
        self.said: list[str] = []
        self.partial_seq = 0
        self.partial_text = ""
        self.words_gone = False
        self._partial_key: tuple = ()
        self._telemetry = AcousticTelemetryBus() if self.settings["quiet_leveling"] else None
        self.out: list = []

    def _listen_for(self, codes: list[str]) -> None:
        streamable = STREAMING_LANGUAGES
        if self.settings["open_languages"]:
            codes, streamable = OPEN_LANGUAGES, frozenset(OPEN_LANGUAGES)
        unstreamable = sorted(set(codes) - streamable)
        if unstreamable:
            raise ConfigError(
                f"cohere streams {sorted(STREAMING_LANGUAGES)}, not {unstreamable}: "
                f"it finalises whole words, so unspaced scripts (zh, ja) cannot stream"
            )
        self.language = codes[0] if len(codes) == 1 else ""
        self.candidates = codes if self.settings["detect_language"] and len(codes) > 1 else []

    def set_languages(self, languages: list[str]) -> None:
        """Added languages count at once, dropped ones stay trusted until the open line ends."""
        codes = [code for code in map(langs.norm_code, languages) if code]
        try:
            self._listen_for(codes)
        except ConfigError as e:
            log.warning("[ASR-LANGUAGES] kept %s: %s", self.home_languages, e)
            return
        self.dropped_languages = (self.dropped_languages | set(self.home_languages)) - set(codes)
        self.home_languages = codes
        self.met_languages |= set(codes)

    def _level_quiet_pcm(self, audio: bytes) -> bytes:
        if self._telemetry is None or not audio:
            return audio
        samples = audio_mod.from_pcm_bytes(audio)
        tel = self._telemetry.observe(samples, vad_active=True)
        leveled = vad_gated_quiet_level(samples, vad_active=True, voiced_rms_db=tel.voiced_rms_db)
        if leveled is samples:
            return audio
        return audio_mod.to_pcm_bytes(leveled)

    async def transcribe(self, audio: bytes) -> list:
        began = self.fed_samples / audio_mod.SAMPLING_RATE
        self.fed_samples += len(audio) // 2
        if self.over_own_voice:
            self.own_voice.append((began, self.fed_samples / audio_mod.SAMPLING_RATE))
        self.heard = (self.heard + audio)[-seconds(HEARD_KEPT_SEC) :]
        audio = self._level_quiet_pcm(audio)
        self.unsettled = (self.unsettled + audio)[-seconds(REPLAY_MAX_SEC) :]
        self._take(await self._heard(b"A", audio))
        if self.cfg.stity.commit.enable_dot_commit:
            self._commit_to_last_sentence_end()
        self._offer_partial()
        if not self.confirmed and not self.pending and not self.words_gone:
            self._settle()
        return await self._drain_judged()

    async def flush(self, reason: str, speech: Speech | None = None) -> list:
        return await self.finish(reason, speech)

    async def finish(self, reason: str = "finish", speech: Speech | None = None) -> list:
        if self.streaming:
            self._take(await self._heard(b"F", b""))
            self.streaming = False
            if self._is_unproven():
                await self._rehear_at_home()
        self._commit_confirmed(reason)
        self._settle()
        self._offer_partial(at_end=True)
        return await self._drain_judged()

    def _is_unproven(self) -> bool:
        limit = self.settings["rehear_confidence"]
        if limit is None or not self.confirmed or not self.home_languages:
            return False
        language = self.language_of(self.confirmed, self.confirmed_languages)
        if language in self.home_languages:
            return False
        score = self.open_confidence()
        if score is None or score < limit:
            return True
        if language not in self.met_languages and turns.word_count(self.confirmed) < MIN_NEWCOMER_WORDS:
            return True
        self.met_languages.add(language)
        return False

    async def _rehear_at_home(self) -> None:
        first = (
            self.confirmed,
            self.confirmed_languages,
            self.confirmed_speakers,
            self.confirmed_scores,
            self.confirmed_spans,
            self.heard_language,
            self.latin_language,
            self.current_speaker,
        )
        candidates = self.candidates
        self.candidates = self.home_languages
        self._drop_confirmed(len(self.confirmed_languages))
        try:
            await self._open_stream(self.unsettled)
            self._take(await self._send(b"W", self.unsettled))
            self._drop_confirmed(count_already_said(self.said, self.confirmed.split()))
        except (ProcessError, OSError, TimeoutError) as e:
            log.warning("[ASR-REHEAR] %s: %s", type(e).__name__, e)
            self._drop_confirmed(len(self.confirmed_languages))
        self.candidates, self.streaming = candidates, False
        score = self.open_confidence()
        language = self.language_of(self.confirmed, self.confirmed_languages) if self.confirmed else ""
        accepted = language in self.home_languages and score is not None and score >= self.settings["rehear_confidence"]
        log.info("[ASR-REHEAR] %s %r -> %r (%s, %s)", "took" if accepted else "kept", logging.said(first[0]), logging.said(self.confirmed), language, score)
        if not accepted:
            (
                self.confirmed,
                self.confirmed_languages,
                self.confirmed_speakers,
                self.confirmed_scores,
                self.confirmed_spans,
                self.heard_language,
                self.latin_language,
                self.current_speaker,
            ) = first

    def _settle(self) -> None:
        self.unsettled = self.unsettled[-seconds(REPLAY_TAIL_SEC) :]
        self.said = self.said[-SAID_WORDS_KEPT:]

    async def _heard(self, op: bytes, payload: bytes) -> dict:
        try:
            if not self.streaming:
                await self._open_stream(payload)
            return await self._send(op, payload)
        except (ProcessError, OSError, TimeoutError) as e:
            log.warning("[ASR-RECOVER] %s: %s", type(e).__name__, e)
        reply = await self._replay()
        return await self._send(op, payload) if op == b"F" else {**reply, "final": "", "scores": []}

    async def _replay(self) -> dict:
        self.streaming = False
        await self.close()
        await self._start_shared_worker()
        self.reader, self.writer, _ = await self._connect()
        await self._open_stream(self.unsettled)
        self._drop_confirmed(len(self.confirmed_languages))
        reply = await self._send(b"A", self.unsettled)
        self._take(reply)
        again = count_already_said(self.said, self.confirmed.split())
        self._drop_confirmed(again)
        log.info("[ASR-RECOVER] replayed %.1fs, %d words already said", len(self.unsettled) / seconds(1), again)
        return reply

    async def _start_shared_worker(self) -> None:
        port = self.settings["port"]
        start = _starting.get(port)
        if start is None or start.done():
            start = _starting[port] = asyncio.create_task(self._start_worker_unless_running())
            start.add_done_callback(lambda t: t.cancelled() or t.exception())
        await asyncio.shield(start)

    async def _start_worker_unless_running(self) -> None:
        if await self._worker_is_up():
            log.info("[LOAD] reusing running cohere worker on port %d", self.settings["port"])
            return
        kw = self.settings
        command = uv_command(
            WORKER_PROJECT,
            "python",
            WORKER_PROJECT / "worker.py",
            model=kw["model"],
            device=kw.get("device"),
            quant=kw.get("quant"),
            host=HOST,
            port=kw["port"],
        )
        worker = ManagedProcess(
            WORKER_NAME,
            command,
            ready=self._worker_is_up,
            startup_timeout_sec=kw.get("startup_timeout_sec", 900.0),
        )
        await worker.start()

    async def _worker_is_up(self) -> bool:
        try:
            _, writer, _ = await self._connect()
        except (OSError, TimeoutError):
            return False
        writer.close()
        return True

    async def _connect(self):
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(HOST, self.settings["port"]), CONNECT_TIMEOUT_SEC
        )
        hello = json.loads(await asyncio.wait_for(reader.readline(), CONNECT_TIMEOUT_SEC))
        want_quant = self.settings.get("quant") or "none"
        if hello["model"] != self.settings["model"] or hello.get("quant", "none") != want_quant:
            writer.close()
            raise ConfigError(
                f"port {self.settings['port']} serves {hello['model']!r} ({hello.get('quant', 'none')}), "
                f"not {self.settings['model']!r} ({want_quant})"
            )
        return reader, writer, hello

    async def _open_stream(self, audio: bytes) -> None:
        self.met_languages -= self.dropped_languages
        self.dropped_languages = set()
        self.stream_began = (self.fed_samples - len(audio) // 2) / audio_mod.SAMPLING_RATE
        policy = {key.removesuffix("_sec"): self.settings[key] for key in POLICY_DEFAULTS}
        policy["num_beams"] = self.settings["num_beams"]
        policy["escape_loops"] = self.settings["escape_loops"]
        policy["recover_gap"] = self.settings["recover_gap_sec"]
        policy["sure_end"] = self.settings["sure_end_confidence"]
        policy["sure_end_margin"] = self.settings["sure_end_margin"]
        policy["sure_mid_margin"] = self.settings["sure_mid_margin"]
        policy["eol_edge_sec"] = self.settings["eol_edge_sec"]
        policy["speculative_decode"] = self.settings["speculative_decode"]
        policy["early_speak"] = self.settings["early_speak"]
        policy["speaker_diarization"] = self.settings["speaker_diarization"]
        policy["overlap_detection"] = self.settings["overlap_detection"] or self.settings["overlap_recovery"]
        policy["overlap_recovery"] = self.settings["overlap_recovery"]
        policy["speaker_lang_prior"] = self.settings["speaker_lang_prior"]
        policy["speaker_match_threshold"] = self.settings["speaker_match_threshold"]
        start = {
            "language": self.language or None,
            "languages": self.candidates,
            "language_tail": self.settings["language_tail_sec"],
            "reset_speakers": self._reset_speakers,
            "policy": policy,
        }
        self._take(await self._send(b"S", json.dumps(start).encode()))
        self._reset_speakers = False
        self.current_speaker = ""
        self.speaker_scores = ()
        self.streaming = True

    async def _send(self, op: bytes, payload: bytes) -> dict:
        if self.writer is None:
            raise ProcessError("no connection to the cohere worker")
        self.writer.write(HEADER.pack(op, len(payload)) + payload)
        await self.writer.drain()
        line = await asyncio.wait_for(self.reader.readline(), REPLY_TIMEOUT_SEC)
        if not line:
            raise ProcessError(f"cohere worker closed the connection; see {WORKER_LOG}")
        reply = json.loads(line)
        if "error" in reply:
            raise ProcessError(f"cohere worker failed: {reply['error']}; see {WORKER_LOG}")
        return reply

    async def recover_echo_bargein(
        self,
        mic_audio: np.ndarray,
        ref_audios: list[np.ndarray],
        spoken_text: str,
    ) -> Transcribed | None:
        if (
            not self.streaming
            or self.writer is None
            or mic_audio.size < int(0.8 * audio_mod.SAMPLING_RATE)
            or not ref_audios
        ):
            return None
        try:
            refs_b64 = [
                base64.b64encode(
                    (np.clip(np.asarray(r, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                ).decode()
                for r in ref_audios
            ]
            meta = json.dumps({"spoken_text": spoken_text, "refs": refs_b64}, ensure_ascii=False).encode()
            pcm = (np.clip(np.asarray(mic_audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            reply = await self._send(b"E", struct.pack(">I", len(meta)) + meta + pcm)
        except Exception as exc:
            log.warning("[BARGEIN] echo barge-in recovery skipped: %r", exc)
            await self.close()
            return None
        text = (reply.get("text") or "").strip()
        if not text:
            if reply.get("pure_echo"):
                return Transcribed(
                    original="",
                    language="",
                    commit_reason="pure_echo",
                    decision_audio_sec=round(self.fed_samples / audio_mod.SAMPLING_RATE, 3),
                    committed_elapsed_sec=round(timing.elapsed() or 0.0, 4),
                )
            return None
        return Transcribed(
            original=turns.without_needless_spaces(text),
            language=reply.get("language") or self.heard_language,
            commit_reason="bargein",
            decision_audio_sec=round(self.fed_samples / audio_mod.SAMPLING_RATE, 3),
            committed_elapsed_sec=round(timing.elapsed() or 0.0, 4),
            confidence=reply.get("confidence"),
            speaker=reply.get("speaker") or "",
        )

    def _take(self, reply: dict) -> None:
        self.heard_language = reply.get("language") or self.language
        added = reply["final"].split()
        scores = reply.get("scores") or []
        scores = scores if len(scores) == len(added) else [mean_score(scores)] * len(added)
        spans = reply.get("spans") or []
        spans = spans if len(spans) == len(added) else [None] * len(added)
        added, scores, spans = split_clauses(added, scores, spans)
        self.confirmed = " ".join(self.confirmed.split() + added)
        self.latin_language = reply.get("latin") or self.latin_language
        if "speaker" in reply:
            self.current_speaker = reply.get("speaker") or ""
            self.speaker_scores = tuple(reply.get("speaker_scores") or ())
        self.confirmed_languages += [self.word_language_heard()] * len(added)
        self.confirmed_speakers += [self.current_speaker] * len(added)
        self.confirmed_scores += scores
        self.confirmed_spans += [span and (self.stream_began + span[0], self.stream_began + span[1]) for span in spans]
        self.pending = reply["pending"].strip()
        self.ready_end = (reply.get("ready_end") or "").strip()
        self.ready_end_eol = (reply.get("ready_end_eol") or "").strip()
        self.decode_step = int(reply.get("step") or self.decode_step)
        for sec in reply.get("secondary") or ():
            text = (sec.get("text") or "").strip()
            if not text:
                continue
            self.out.append(
                Transcribed(
                    original=turns.without_needless_spaces(text),
                    language=sec.get("language") or self.heard_language,
                    commit_reason="overlap",
                    decision_audio_sec=round(self.fed_samples / audio_mod.SAMPLING_RATE, 3),
                    committed_elapsed_sec=round(timing.elapsed() or 0.0, 4),
                    confidence=sec.get("confidence"),
                    speaker=sec.get("speaker") or "",
                )
            )

    def word_language_heard(self) -> str:
        if self.settings["open_languages"] and self.heard_language not in turns.LATIN_LANGUAGES:
            return self.latin_language or self.heard_language
        return self.heard_language

    def open_confidence(self) -> float | None:
        return confidence(self.confirmed_scores)

    def _commit_to_last_sentence_end(self) -> None:
        cut, reason = self._find_cut(self.confirmed.split())
        if cut:
            self._commit_confirmed(reason, cut)

    def _find_cut(self, words: list[str]) -> tuple[int, str]:
        kw = self.settings
        end = max((i for i, word in enumerate(words, 1) if SENTENCE_END.search(word)), default=0)
        if end and turns.word_count(" ".join(words[:end])) >= kw["min_commit_words"]:
            return end, "dot"
        if kw["cut_at_language_turns"] and kw["split_language_turns"]:
            heard = list(self.confirmed_languages[: len(words)])
            if len(heard) < len(words):
                heard += [self.word_language_heard()] * (len(words) - len(heard))
            lang_cuts = turns.language_turns(words, heard)
            if lang_cuts and turns.word_count(" ".join(words[: lang_cuts[0]])) >= kw["min_commit_words"]:
                cut = lang_cuts[0]
                return cut, ("dot" if SENTENCE_END.search(words[cut - 1]) else "seg")
        cut = find_clause_cut(words, kw["clause_commit_min_words"])
        if not cut and kw["cut_at_unmarked_ends"]:
            cut = find_unmarked_end(words, max(kw["min_commit_words"], 1))
        return cut or find_run_on_cut(words, kw["max_commit_words"], kw["cut_at_connectives"]), "seg"

    def _commit_confirmed(self, reason: str, cut: int | None = None) -> None:
        words = self.confirmed.split()
        cut = len(words) if cut is None else cut
        speakers = getattr(self, "confirmed_speakers", [])[:cut]
        self._commit(
            " ".join(words[:cut]),
            reason,
            self.confirmed_languages[:cut],
            self.confirmed_scores[:cut],
            speakers,
            self.confirmed_spans[:cut],
        )
        self._drop_confirmed(cut)
        self.ready_end = ""
        self.ready_end_eol = ""

    def _drop_confirmed(self, cut: int) -> None:
        self.confirmed = " ".join(self.confirmed.split()[cut:])
        self.confirmed_languages = self.confirmed_languages[cut:]
        if hasattr(self, "confirmed_speakers"):
            self.confirmed_speakers = self.confirmed_speakers[cut:]
        self.confirmed_scores = self.confirmed_scores[cut:]
        self.confirmed_spans = self.confirmed_spans[cut:]

    def _commit(
        self,
        text: str,
        reason: str,
        word_languages: list[str],
        scores: list = (),
        word_speakers: list[str] = (),
        spans: list = (),
    ) -> None:
        words = text.split()
        self.said += words
        cuts = turns.language_turns(words, word_languages) if self.settings["split_language_turns"] else []
        for start, end in zip([0, *cuts], [*cuts, len(words)]):
            self._commit_turn(
                " ".join(words[start:end]),
                reason,
                word_languages[start:end],
                scores[start:end],
                word_speakers[start:end],
                spans[start:end],
            )

    def language_of(self, text: str, word_languages: list[str]) -> str:
        if self.settings["open_languages"]:
            return turns.spoken_language(text.split(), word_languages)
        return commit_language(
            text,
            word_languages,
            self.candidates,
            self.language,
            script_guard=self.settings["script_language_guard"],
        )

    def _commit_turn(
        self,
        text: str,
        reason: str,
        word_languages: list[str],
        scores: list = (),
        word_speakers: list[str] = (),
        spans: list = (),
    ) -> None:
        if not text:
            return
        self._give_up_gone_words(text)
        timed = [span for span in spans if span]
        if timed and self._is_line_unvoiced(timed[0][0], timed[-1][1]):
            self._drop_line(text)
            return
        now = self.fed_samples / audio_mod.SAMPLING_RATE
        began, ended = (timed[0][0], timed[-1][1]) if timed else (self.line_ended_at, now)
        self.line_audio[len(self.out)] = self._audio_between(*singing.judged_span(began, ended))
        self.line_ended_at = ended
        speaker = ""
        if self.settings["speaker_diarization"]:
            counts = Counter(s for s in word_speakers if s)
            speaker = counts.most_common(1)[0][0] if counts else self.current_speaker
        self.out.append(
            Transcribed(
                original=turns.without_needless_spaces(text),
                language=self.language_of(text, word_languages),
                confidence=confidence(scores),
                commit_reason=reason,
                decision_audio_sec=round(self.fed_samples / audio_mod.SAMPLING_RATE, 3),
                committed_elapsed_sec=round(timing.elapsed() or 0.0, 4),
                speaker=speaker,
                speaker_scores=self.speaker_scores if speaker else (),
            )
        )
        self.partial_text = ""
        note_commit = getattr(self._vad, "note_commit", None)
        if note_commit is not None:
            note_commit(now)

    def _audio_between(self, start: float, end: float) -> np.ndarray:
        kept_from = self.fed_samples - len(self.heard) // 2
        first, last = (max(0, round(at * audio_mod.SAMPLING_RATE) - kept_from) for at in (start, end))
        return audio_mod.from_pcm_bytes(self.heard[2 * first : 2 * last])

    def _heard_between(self, start: float, end: float) -> list:
        found = []
        for window in reversed(getattr(getattr(self, "_vad", None), "heard", None) or ()):
            if window.end <= start:
                break
            if window.start < end:
                found.append(window)
        return found

    def _is_over_own_voice(self, windows: list) -> bool:
        start, end = windows[-1].start, windows[0].end
        return any(since < end and to > start for since, to in self.own_voice)

    def _is_quiet_without_voice(self, windows: list, level_db: float) -> bool:
        return (
            len(self.line_levels) >= MIN_LINE_LEVELS
            and self._is_over_own_voice(windows)
            and sum(w.end - w.start for w in windows if w.voiced) < self.settings["min_voiced_sec"]
            and level_db <= median(self.line_levels) - UNVOICED_QUIETER_DB
        )

    def _is_line_unvoiced(self, start: float, end: float) -> bool:
        if self.settings["min_voiced_sec"] <= 0:
            return False
        windows = self._heard_between(start - WORD_TIME_SLACK_SEC, end + WORD_TIME_SLACK_SEC)
        if not windows:
            return False
        level_db = loud_level(windows)
        unvoiced = end - start < MAX_UNVOICED_LINE_SEC and self._is_quiet_without_voice(windows, level_db)
        self.line_levels.append(level_db)
        return unvoiced

    def is_open_line_unvoiced(self) -> bool:
        if self.settings["min_voiced_sec"] <= 0:
            return False
        now = self.fed_samples / audio_mod.SAMPLING_RATE
        windows = self._heard_between(self.line_ended_at, now)
        latest = [w for w in windows if w.end > now - MAX_UNVOICED_LINE_SEC]
        return bool(latest) and self._is_quiet_without_voice(windows, loud_level(latest))

    def _drop_line(self, text: str) -> None:
        self.lines_dropped += 1
        log.info("[ASR-UNVOICED] dropped %r: quiet, and hardly any voice was detected while it was said", logging.said(text))
        self._offer_no_text()

    def _offer_no_text(self) -> None:
        nothing = ("", "", "")
        if self._partial_key == nothing:
            return
        self._partial_key = nothing
        self.partial_text = ""
        self.partial_seq += 1
        self.out.append(Partial(text="", language=self.heard_language, seq=self.partial_seq))

    def _vad_silence_sec(self) -> float:
        vad = getattr(self, "_vad", None)
        if vad is None:
            return 0.0
        consumed = getattr(vad, "consumed", 0)
        voiced_until = getattr(vad, "voiced_until", 0.0)
        if consumed <= 0 or not voiced_until:
            return 0.0
        return max(0.0, consumed / audio_mod.SAMPLING_RATE - voiced_until)

    def _is_voice_heard(self) -> bool:
        vad = getattr(self, "_vad", None)
        return bool(getattr(vad, "voiced_until", 0.0)) and round(self._vad_silence_sec(), 2) == 0

    def _partial_language(self) -> str:
        words = self.confirmed.split()
        pending = self.pending.split()
        if not self.settings["partial_language_from_text"] or not (words or pending):
            return self.heard_language
        heard = self.confirmed_languages + [self.word_language_heard()] * len(pending)
        return self.language_of(" ".join(words + pending), heard)

    def _give_up_gone_words(self, text: str) -> None:
        if not self.words_gone:
            return
        if bare(self.partial_text.split()[:HELD_WORDS]) != bare(text.split()[:HELD_WORDS]):
            self._offer_no_text()
        self.words_gone = False

    def _offer_partial(self, *, at_end: bool = False) -> None:
        text = turns.without_needless_spaces(f"{self.confirmed} {self.pending}".strip())
        if text and self.is_open_line_unvoiced():
            self._offer_no_text()
            return
        sil = round(self._vad_silence_sec(), 2)
        if text:
            self._give_up_gone_words(text)
        elif not at_end and self._is_voice_heard() and len(self.partial_text.split()) >= HELD_WORDS:
            self.words_gone = True
            return
        self.words_gone = False
        key = (text, self.ready_end, self.ready_end_eol if sil >= 0.25 else "")
        if key == getattr(self, "_partial_key", ()):
            return
        self._partial_key = key
        self.partial_text = text
        self.partial_seq += 1
        self.out.append(
            Partial(
                text=text,
                language=self._partial_language(),
                seq=self.partial_seq,
                confirmed=self.confirmed,
                pending=self.pending,
                ready_end=self.ready_end,
                ready_end_eol=self.ready_end_eol,
                decode_step=self.decode_step,
                confidence=self.open_confidence(),
                vad_silence_sec=sil,
                speaker=self.current_speaker,
                mixes_languages=self._mixes_languages(),
            )
        )

    def _mixes_languages(self) -> bool:
        if not self.settings["split_language_turns"]:
            return False
        words = f"{self.confirmed} {self.pending}".split()
        heard = [*self.confirmed_languages, *[self.word_language_heard()] * len(words)]
        return bool(turns.language_turns(words, heard[: len(words)]))

    async def _drain_judged(self) -> list:
        lines, self.line_audio = self.line_audio, {}
        out = self._drain()
        for i, audio in lines.items():
            out[i] = replace(out[i], singing=await asyncio.to_thread(singing.detector.score, audio))
        return out

    def _drain(self) -> list:
        out, self.out = self.out, []
        return out
