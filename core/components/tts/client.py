import base64
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from core.components import needs as checks

from .openvoice import DEFAULT_OPENVOICE_DIR, OPENVOICE_FILES, OPENVOICE_REPO
from .supertonic import DEFAULT_SUPERTONIC_DIR, SUPERTONIC_FILES, SUPERTONIC_REPO

DEFAULT_TTS_PYTHON = (
    Path(__file__).resolve().parent.parent / "transcription" / "cohere" / ".venv" / "bin" / "python"
)
STDERR_LINES = 20
CLOSE_TIMEOUT_SEC = 3.0


def choose_python(python_bin: str | Path | None) -> Path:
    if python_bin:
        return Path(python_bin)
    return DEFAULT_TTS_PYTHON if DEFAULT_TTS_PYTHON.is_file() else Path(sys.executable)


def needs(*, mode: str, python_bin: str | Path | None = None) -> list[checks.Missing]:
    off = "Speech would be off."
    models = [(DEFAULT_SUPERTONIC_DIR, SUPERTONIC_FILES, SUPERTONIC_REPO, off)]
    if mode == "openvoice":
        lost = "Lines spoken in a speaker's own voice would fail."
        models.append((DEFAULT_OPENVOICE_DIR, OPENVOICE_FILES, OPENVOICE_REPO, lost))
    missing = []
    for folder, files, repo, lost in models:
        absent = [name for name in files if checks.file(folder / name, lost, "")]
        if absent:
            missing.append(
                checks.Missing(
                    checks.Level.WARN,
                    f"The voice model in {folder} lacks {', '.join(absent)}. {lost}",
                    f"uvx hf download {repo} --local-dir {folder}",
                )
            )
    python = choose_python(python_bin)
    lacks = "onnxruntime and numpy"
    try:
        found = subprocess.run(
            [str(python), "-c", "import importlib.util as u, sys; "
             "sys.exit(not (u.find_spec('onnxruntime') and u.find_spec('numpy')))"],
            capture_output=True,
            timeout=10,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        found, lacks = False, "a Python that runs"
    if not found:
        missing.append(
            checks.Missing(
                checks.Level.WARN,
                f"The voice process needs {lacks}, and {python} does not provide it. {off}",
                "set STITY_TTS__PYTHON_BIN to a Python that has onnxruntime and numpy"
                if python_bin
                else f"uv sync --inexact --project {DEFAULT_TTS_PYTHON.parents[2]}",
            )
        )
    return missing


class TtsProcessError(RuntimeError):
    pass


class SubprocessTtsClient:
    def __init__(
        self,
        *,
        mode: str = "supertonic",
        threads: int | None = None,
        steps: int = 5,
        tau: float = 0.3,
        pin_ecores: bool | None = None,
        python_bin: str | Path | None = None,
        timeout_sec: float = 15.0,
        start_timeout_sec: float = 60.0,
        auto_start: bool = True,
        command: list[str] | None = None,
    ):
        self.mode = mode
        self.threads = int(threads if threads is not None else (6 if mode == "openvoice" else 4))
        self.steps = int(steps)
        self.tau = float(tau)
        self.pin_ecores = (mode == "supertonic") if pin_ecores is None else bool(pin_ecores)
        self.python_bin = choose_python(python_bin)
        self.timeout_sec = float(timeout_sec)
        self.start_timeout_sec = float(start_timeout_sec)
        self.auto_start = bool(auto_start)
        self._command = command
        self._proc: subprocess.Popen[str] | None = None
        self._replies: queue.Queue[str | None] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=STDERR_LINES)
        self._lock = threading.Lock()
        self._closed = False
        self._seq = 0

    @property
    def alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def start(self) -> dict:
        with self._lock:
            return self._start_locked()

    def _start_locked(self) -> dict:
        if self._closed:
            raise TtsProcessError("TTS client is closed")
        if self.alive:
            return {"ok": True, "reused": True}
        env = dict(os.environ)
        env["OMP_WAIT_POLICY"] = "PASSIVE"
        env["CUDA_VISIBLE_DEVICES"] = ""
        repo_root = str(Path(__file__).resolve().parents[3])
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root
        proc = subprocess.Popen(
            self._command or self._worker_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        self._proc = proc
        self._replies = queue.Queue()
        self._stderr = deque(maxlen=STDERR_LINES)
        for target, args in (
            (self._read_replies, (proc, self._replies)),
            (self._read_stderr, (proc, self._stderr)),
        ):
            threading.Thread(target=target, args=args, name="tts-client", daemon=True).start()
        reply = self._send_locked({"cmd": "ping"}, self.start_timeout_sec)
        if not reply.get("ok"):
            self._kill()
            raise TtsProcessError(f"TTS worker failed to start: {reply.get('error')}")
        return reply

    def _worker_command(self) -> list[str]:
        return [
            str(self.python_bin),
            "-m",
            "core.components.tts.worker_proc",
            "--mode",
            self.mode,
            "--threads",
            str(self.threads),
            "--steps",
            str(self.steps),
            "--tau",
            str(self.tau),
        ] + ([] if self.pin_ecores else ["--no-pin"])

    @staticmethod
    def _read_replies(proc: subprocess.Popen, replies: queue.Queue) -> None:
        with proc.stdout:
            for line in proc.stdout:
                replies.put(line)
        replies.put(None)

    @staticmethod
    def _read_stderr(proc: subprocess.Popen, lines: deque) -> None:
        with proc.stderr:
            for line in proc.stderr:
                lines.append(line.rstrip())

    def _send_locked(self, payload: dict, timeout_sec: float | None = None) -> dict:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise TtsProcessError("TTS worker subprocess is not running")
        self._seq += 1
        request_id = str(self._seq)
        timeout = self.timeout_sec if timeout_sec is None else timeout_sec
        deadline = time.monotonic() + timeout
        try:
            proc.stdin.write(json.dumps({**payload, "id": request_id}, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            while True:
                line = self._replies.get(timeout=max(0.0, deadline - time.monotonic()))
                if line is None:
                    self._kill()
                    raise TtsProcessError(
                        "TTS worker subprocess exited: " + " | ".join(self._stderr or ["no stderr"])
                    )
                try:
                    reply = json.loads(line)
                except ValueError:
                    continue
                if isinstance(reply, dict) and reply.get("id") == request_id:
                    return reply
        except queue.Empty:
            self._kill()
            raise TtsProcessError(f"TTS worker gave no answer in {timeout:g}s") from None
        except (OSError, ValueError) as e:
            self._kill()
            raise TtsProcessError(f"TTS worker pipe failed: {e}") from e

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.kill()
        proc.wait()
        with contextlib.suppress(OSError):
            proc.stdin.close()

    def observe_speaker(self, speaker_id: str, pcm16_bytes: bytes, sample_rate: int = 16000) -> dict:
        with self._lock:
            if not self.alive:
                return {"ok": False}
            return self._send_locked(
                {
                    "cmd": "observe",
                    "speaker_id": speaker_id,
                    "sample_rate": sample_rate,
                    "pcm16_b64": base64.b64encode(pcm16_bytes).decode("ascii"),
                }
            )

    def synthesize(
        self,
        text: str,
        *,
        lang: str = "en",
        speaker_id: str = "",
        speed: float = 1.0,
        voice: str = "",
        sample_rate: int = 0,
        tail_sec: float | None = None,
    ) -> dict:
        with self._lock:
            if self.auto_start:
                self._start_locked()
            return self._send_locked(
                {
                    "cmd": "synthesize",
                    "text": text,
                    "lang": lang,
                    "speaker_id": speaker_id,
                    "speed": speed,
                    "voice": voice,
                    "sample_rate": sample_rate,
                    "tail_sec": tail_sec,
                }
            )

    def clear_speakers(self, speaker_id: str = "") -> dict:
        with self._lock:
            if not self.alive:
                return {"ok": True}
            return self._send_locked({"cmd": "clear_speakers", "speaker_id": speaker_id})

    def close(self) -> None:
        self._closed = True
        if not self._lock.acquire(timeout=CLOSE_TIMEOUT_SEC):
            proc = self._proc
            if proc is not None:
                proc.kill()
            self._lock.acquire()
        try:
            proc = self._proc
            if proc is None:
                return
            try:
                if proc.poll() is None:
                    proc.stdin.write(json.dumps({"cmd": "shutdown", "id": "close"}) + "\n")
                    proc.stdin.flush()
                proc.wait(timeout=CLOSE_TIMEOUT_SEC)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            self._kill()
        finally:
            self._lock.release()
