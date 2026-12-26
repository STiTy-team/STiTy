import base64
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

DEFAULT_TTS_PYTHON = (
    Path(__file__).resolve().parent.parent / "transcription" / "cohere" / ".venv" / "bin" / "python"
)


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
    ):
        self.mode = mode
        self.threads = int(threads if threads is not None else (6 if mode == "openvoice" else 4))
        self.steps = int(steps)
        self.tau = float(tau)
        self.pin_ecores = (mode == "supertonic") if pin_ecores is None else bool(pin_ecores)
        self.python_bin = Path(python_bin) if python_bin else (
            DEFAULT_TTS_PYTHON if DEFAULT_TTS_PYTHON.is_file() else Path(sys.executable)
        )
        self.timeout_sec = float(timeout_sec)
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._seq = 0

    def start(self) -> dict:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {"ok": True, "reused": True}
            env = dict(os.environ)
            env["OMP_WAIT_POLICY"] = "PASSIVE"
            env["CUDA_VISIBLE_DEVICES"] = ""
            repo_root = str(Path(__file__).resolve().parents[3])
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root
            self._proc = subprocess.Popen(
                [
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
                ] + ([] if self.pin_ecores else ["--no-pin"]),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
            )
            return self._send_locked({"cmd": "ping"})

    def _send_locked(self, payload: dict) -> dict:
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("TTS worker subprocess is not running")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._seq += 1
        req = dict(payload)
        req["id"] = str(self._seq)
        self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("TTS worker subprocess closed stdout unexpectedly")
        return json.loads(line)

    def observe_speaker(self, speaker_id: str, pcm16_bytes: bytes, sample_rate: int = 16000) -> dict:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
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
    ) -> dict:
        self.start()
        with self._lock:
            return self._send_locked(
                {
                    "cmd": "synthesize",
                    "text": text,
                    "lang": lang,
                    "speaker_id": speaker_id,
                    "speed": speed,
                    "voice": voice,
                }
            )

    def clear_speakers(self, speaker_id: str = "") -> dict:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return {"ok": True}
            return self._send_locked({"cmd": "clear_speakers", "speaker_id": speaker_id})

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is None:
                return
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "shutdown", "id": "close"}) + "\n")
                    proc.stdin.flush()
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()
