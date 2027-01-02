"""Hy-MT2 on the CPU: a llama.cpp server behind the same `generate` the GPU engine has.

The reply is read as text, not as tokens: while streaming, llama-server leaves out the tokens
that end in the middle of a letter, which breaks Korean.
"""

import atexit
import http.client
import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from core.errors import ProcessError
from core.utils import logging
from core.utils.process import _die_with_parent

logger = logging.getLogger(__name__)

GGUF_FILES = {"tencent/Hy-MT2-1.8B": ("tencent/Hy-MT2-1.8B-GGUF", "Hy-MT2-1.8B-Q4_K_M.gguf")}
OLLAMA_PROGRAM = "/usr/lib/ollama/llama-server"
THREADS = 4
CONTEXT_TOKENS = 2048
STARTUP_SEC = 60.0
REPLY_SEC = 30.0


def find_program() -> str | None:
    return shutil.which("llama-server") or shutil.which(OLLAMA_PROGRAM)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class CpuHyMTEngine:
    process: subprocess.Popen | None = None

    def __init__(self, model_name: str, *, threads: int = THREADS):
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        if find_program() is None:
            raise ProcessError("llama-server is not installed")
        self.weights = hf_hub_download(*GGUF_FILES[model_name])
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.threads = threads
        atexit.register(self.close)
        self._start()

    def _start(self) -> None:
        self.port = free_port()
        self.log_path = Path(tempfile.gettempdir()) / f"cpu-translator-{self.port}.log"
        with open(self.log_path, "wb") as log_file:
            self.process = subprocess.Popen(
                [find_program(), "-m", self.weights, "--host", "127.0.0.1", "--port", str(self.port),
                 "-t", str(self.threads), "-ngl", "0", "-c", str(CONTEXT_TOKENS), "-np", "1", "--no-webui"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                preexec_fn=_die_with_parent,
            )
        try:
            self._wait_ready()
        except Exception:
            self.close()
            raise
        logger.info("[local-translate] CPU translator ready (pid %d)", self.process.pid)

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + STARTUP_SEC
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise ProcessError(f"llama-server stopped while starting; see {self.log_path}")
            try:
                if self._request("GET", "/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.1)
        raise ProcessError(f"llama-server was not ready within {STARTUP_SEC:g}s; see {self.log_path}")

    def _request(self, method: str, path: str, body: dict | None = None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=REPLY_SEC)
        try:
            payload = None if body is None else json.dumps(body)
            connection.request(method, path, payload, {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        eos_ids: set[int],
        on_token=None,
        given_up: threading.Event | None = None,
        target_lang: str = "",
    ) -> list[int]:
        if self.process.poll() is not None:
            logger.warning("[local-translate] the CPU translator died (code %s); starting it again", self.process.returncode)
            self._start()
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=REPLY_SEC)
        text = ""
        try:
            connection.request(
                "POST", "/completion",
                json.dumps({
                    "prompt": list(prompt_ids), "n_predict": max_new_tokens, "temperature": 0.0,
                    "stream": True, "cache_prompt": True,
                }),
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            if response.status != 200:
                raise ProcessError(f"llama-server answered {response.status}: {response.read()[:200]!r}")
            for line in response:
                if given_up is not None and given_up.is_set():
                    return []
                if not line.startswith(b"data: "):
                    continue
                piece = json.loads(line[6:])
                if "error" in piece:
                    raise ProcessError(f"llama-server failed: {piece['error']}")
                text += piece.get("content") or ""
                if piece.get("stop"):
                    return self._ids(text)
                if piece.get("content") and on_token is not None:
                    on_token(self._ids(text))
            raise ProcessError("llama-server closed the connection before the reply was complete")
        finally:
            connection.close()

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
