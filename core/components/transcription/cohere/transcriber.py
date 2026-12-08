import asyncio
import json
import re
import struct
import tempfile
from pathlib import Path

from core.errors import ConfigError, ProcessError
from core.utils import audio as audio_mod
from core.utils import cache, langs, logging, timing
from core.utils.process import ManagedProcess, uv_command

from .. import transcribers
from ...registry import Partial, Speech, Transcribed
from ..base import Transcriber

log = logging.getLogger(__name__)

WORKER_PROJECT = Path(__file__).parent
DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
DEFAULT_PORT = 8767
HOST = "127.0.0.1"
WORKER_NAME = "cohere-worker"
WORKER_LOG = Path(tempfile.gettempdir()) / f"{WORKER_NAME}.log"
STREAMING_LANGUAGES = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ko", "nl", "pl", "pt", "vi"}
)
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
SENTENCE_END = re.compile(r"[.?!]$")


@transcribers.register("cohere")
class CohereTranscriber(Transcriber):
    SETTINGS = {
        "model": ("model", str),
        "device": ("device", str),
        "port": ("port", int),
        "startup_timeout_sec": ("startup_timeout_sec", float),
        "hop_sec": ("hop_sec", float),
        "poll_sec": ("poll_sec", float),
        "window_sec": ("window_sec", float),
        "keep_sec": ("keep_sec", float),
        "agreement": ("agreement", int),
        "endpoint_silence_sec": ("endpoint_silence_sec", float),
    }

    reader = None
    writer = None

    @classmethod
    def validate(cls, options: dict, *, kind: str = "transcription") -> dict:
        out = super().validate(options, kind=kind)
        out.setdefault("model", DEFAULT_MODEL)
        out.setdefault("port", DEFAULT_PORT)
        for key, value in POLICY_DEFAULTS.items():
            out.setdefault(key, value)
        return out

    async def load(self) -> None:
        kw = self.settings
        await cache.load(
            ("cohere-worker", kw["port"], kw["model"]), self._start_worker_unless_running
        )
        self.reader, self.writer, hello = await self._connect()
        log.info("[LOAD] cohere transcription %s on %s", hello["model"], hello["device"])

    async def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def start(self, languages: list[str] | None = None, **_) -> None:
        codes = [code for code in map(langs.norm_code, languages or ()) if code]
        unstreamable = sorted(set(codes) - STREAMING_LANGUAGES)
        if unstreamable:
            raise ConfigError(
                f"cohere streams {sorted(STREAMING_LANGUAGES)}, not {unstreamable}: "
                f"it finalises whole words, so unspaced scripts (zh, ja) cannot stream"
            )
        self.language = codes[0] if len(codes) == 1 else ""
        self.streaming = False
        self.confirmed = ""
        self.pending = ""
        self.fed_samples = 0
        self.partial_seq = 0
        self.partial_text = ""
        self.out: list = []

    async def transcribe(self, audio: bytes) -> list:
        if not self.streaming:
            await self._open_stream()
        self.fed_samples += len(audio) // 2
        self._take(await self._send(b"A", audio))
        if self.cfg.stity.commit.enable_dot_commit:
            self._commit_to_last_sentence_end()
        self._offer_partial()
        return self._drain()

    async def flush(self, reason: str, speech: Speech | None = None) -> list:
        return await self.finish(reason, speech)

    async def finish(self, reason: str = "finish", speech: Speech | None = None) -> list:
        if self.streaming:
            self._take(await self._send(b"F", b""))
            self.streaming = False
        self._commit(self.confirmed, reason)
        self.confirmed = ""
        self._offer_partial()
        return self._drain()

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
        if hello["model"] != self.settings["model"]:
            writer.close()
            raise ConfigError(
                f"port {self.settings['port']} serves {hello['model']!r}, not {self.settings['model']!r}"
            )
        return reader, writer, hello

    async def _open_stream(self) -> None:
        policy = {key.removesuffix("_sec"): self.settings[key] for key in POLICY_DEFAULTS}
        start = {"language": self.language or None, "policy": policy}
        self._take(await self._send(b"S", json.dumps(start).encode()))
        self.streaming = True

    async def _send(self, op: bytes, payload: bytes) -> dict:
        self.writer.write(HEADER.pack(op, len(payload)) + payload)
        await self.writer.drain()
        line = await self.reader.readline()
        if not line:
            raise ProcessError(f"cohere worker closed the connection; see {WORKER_LOG}")
        reply = json.loads(line)
        if "error" in reply:
            raise ProcessError(f"cohere worker failed: {reply['error']}; see {WORKER_LOG}")
        return reply

    def _take(self, reply: dict) -> None:
        self.confirmed = " ".join(f"{self.confirmed} {reply['final']}".split())
        self.pending = reply["pending"].strip()

    def _commit_to_last_sentence_end(self) -> None:
        words = self.confirmed.split()
        ends = [i for i, word in enumerate(words) if SENTENCE_END.search(word)]
        if not ends:
            return
        self._commit(" ".join(words[: ends[-1] + 1]), "dot")
        self.confirmed = " ".join(words[ends[-1] + 1 :])

    def _commit(self, text: str, reason: str) -> None:
        if not text:
            return
        self.out.append(
            Transcribed(
                original=text,
                language=self.language,
                commit_reason=reason,
                decision_audio_sec=round(self.fed_samples / audio_mod.SAMPLING_RATE, 3),
                committed_elapsed_sec=round(timing.elapsed() or 0.0, 4),
            )
        )

    def _offer_partial(self) -> None:
        text = f"{self.confirmed} {self.pending}".strip()
        if text == self.partial_text:
            return
        self.partial_text = text
        self.partial_seq += 1
        self.out.append(Partial(text=text, language=self.language, seq=self.partial_seq))

    def _drain(self) -> list:
        out, self.out = self.out, []
        return out
