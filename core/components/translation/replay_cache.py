import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

CACHE_ENV = "STITY_MT_CACHE_PATH"
_NON_SEMANTIC_EXTRA_KEYS = frozenset({"provider", "usage", "stream", "stream_options"})
_REGISTRY_LOCK = threading.Lock()
_REGISTRY: dict[str, "ExactTranslationCache"] = {}


def cache_key(
    *,
    model: str,
    messages: list[dict],
    max_tokens: int,
    reasoning_effort: str,
    extra_body: dict,
    allow_empty: bool,
) -> str:
    semantic_extra = {
        k: v for k, v in (extra_body or {}).items() if k not in _NON_SEMANTIC_EXTRA_KEYS
    }
    payload = {
        "v": 1,
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "reasoning_effort": reasoning_effort or "",
        "extra": semantic_extra,
        "allow_empty": bool(allow_empty),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


class ExactTranslationCache:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=15.0)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS mt_cache ("
            "cache_key TEXT PRIMARY KEY, "
            "reply TEXT NOT NULL, "
            "created_at REAL NOT NULL"
            ")"
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    @classmethod
    def from_env(cls) -> "ExactTranslationCache | None":
        raw = os.environ.get(CACHE_ENV, "").strip()
        if not raw:
            return None
        resolved = str(Path(raw).expanduser().resolve())
        with _REGISTRY_LOCK:
            existing = _REGISTRY.get(resolved)
            if existing is None:
                existing = cls(resolved)
                _REGISTRY[resolved] = existing
            return existing

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT reply FROM mt_cache WHERE cache_key = ?", (key,)
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
            return str(row[0])

    def put(self, key: str, reply: str, *, allow_empty: bool = False) -> None:
        if not reply and not allow_empty:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO mt_cache (cache_key, reply, created_at) VALUES (?, ?, ?)",
                (key, reply, time.time()),
            )
            self._conn.commit()

    def close(self) -> None:
        resolved = str(self.path.resolve())
        with _REGISTRY_LOCK:
            if _REGISTRY.get(resolved) is self:
                _REGISTRY.pop(resolved, None)
        with self._lock:
            self._conn.close()
