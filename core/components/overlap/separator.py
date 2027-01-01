from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
import time

import numpy as np

DEFAULT_TIGER_REPO = "JusperLee/TIGER-speech"
DEFAULT_TIGER_DIR = Path.home() / ".cache/stity_models/overlap/tiger-speech"
SR = 16000
MIN_SEPARATE_SEC = 0.6
MAX_SEPARATE_SEC = 8.0
MIN_TRACK_RMS = 0.008
UNSPACED_LANGS = frozenset({"ja", "zh"})
FILLERS = frozenset({
    "um", "uh", "mm", "hmm", "mmhmm", "yeah", "okay", "ok", "oh", "ah", "mhm",
    "어", "음", "아", "응", "네", "예",
})
_TOKEN_RE = re.compile(r"[a-z0-9']+|[\uac00-\ud7a3]+|[\u3040-\u30ff\u4e00-\u9fff]")


@dataclass(frozen=True)
class SeparationResult:
    tracks: list[np.ndarray]
    latency_ms: float


def _content_units(text: str, lang: str) -> list[str]:
    norm = (text or "").lower().replace("-", " ")
    if lang in UNSPACED_LANGS:
        return [ch for ch in re.sub(r"[\s\W_]+", "", norm)]
    return [tok for tok in _TOKEN_RE.findall(norm) if tok not in FILLERS]


def _hangul_bigrams(text: str) -> set[str]:
    chars = re.sub(r"[^\uac00-\ud7a3]", "", text or "")
    if len(chars) < 2:
        return set(chars)
    return {chars[i : i + 2] for i in range(len(chars) - 1)}


def is_novel_overlap_text(
    candidate: str,
    primary: str,
    *,
    candidate_lang: str = "",
    primary_lang: str = "",
    min_novel_units: int = 3,
    max_overlap_ratio: float = 0.45,
) -> bool:
    cand_units = _content_units(candidate, candidate_lang)
    min_needed = max(4, min_novel_units) if candidate_lang in UNSPACED_LANGS else min_novel_units
    if len(cand_units) < min_needed:
        return False
    prim_units = set(_content_units(primary, candidate_lang))
    if not prim_units:
        return True
    novel = [u for u in cand_units if u not in prim_units]
    shared_ratio = 1.0 - (len(novel) / len(cand_units))
    if len(novel) < min_needed or shared_ratio > max_overlap_ratio:
        return False
    cand_bg = _hangul_bigrams(candidate)
    if len(cand_bg) >= 4:
        prim_bg = _hangul_bigrams(primary)
        if prim_bg:
            bg_overlap = len(cand_bg & prim_bg) / len(cand_bg)
            if bg_overlap > max_overlap_ratio:
                return False
    return True


class TigerSeparator:
    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        repo_id: str = DEFAULT_TIGER_REPO,
        device: str = "auto",
        num_threads: int = 6,
    ):
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_TIGER_DIR
        self.repo_id = repo_id
        self.device_pref = device
        self.num_threads = max(1, int(num_threads))
        self._lock = threading.Lock()
        self._model = None
        self._device = None
        self._failed = False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    def _resolve_files(self) -> tuple[Path, Path]:
        cfg = self.model_dir / "config.json"
        weights = self.model_dir / "model.safetensors"
        if cfg.is_file() and weights.is_file():
            return cfg, weights
        from huggingface_hub import hf_hub_download

        self.model_dir.mkdir(parents=True, exist_ok=True)
        cfg_p = Path(hf_hub_download(self.repo_id, "config.json", local_dir=str(self.model_dir)))
        w_p = Path(hf_hub_download(self.repo_id, "model.safetensors", local_dir=str(self.model_dir)))
        return cfg_p, w_p

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._failed:
            return False
        with self._lock:
            if self._model is not None:
                return True
            if self._failed:
                return False
            try:
                import torch
                from safetensors.torch import load_file

                from ._tiger_arch import TigerNet

                cfg_path, weights_path = self._resolve_files()
                cfg = json.loads(cfg_path.read_text())
                if self.device_pref == "auto":
                    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                else:
                    dev = torch.device(self.device_pref)
                if dev.type == "cpu":
                    torch.set_num_threads(self.num_threads)
                net = TigerNet(**cfg)
                net.load_state_dict(load_file(str(weights_path)), strict=True)
                net.to(dev).eval()
                self._model = net
                self._device = dev
                return True
            except Exception:
                self._failed = True
                return False

    def separate(self, audio: np.ndarray, *, sample_rate: int = SR) -> SeparationResult:
        if not self._ensure_loaded():
            return SeparationResult([], 0.0)
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0 or sample_rate <= 0:
            return SeparationResult([], 0.0)
        if sample_rate != SR:
            n = max(1, round(x.size * SR / sample_rate))
            x = np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)
        if x.size < int(MIN_SEPARATE_SEC * SR):
            return SeparationResult([], 0.0)
        max_n = int(MAX_SEPARATE_SEC * SR)
        if x.size > max_n:
            x = x[-max_n:]
        import torch

        t0 = time.perf_counter()
        with self._lock, torch.no_grad():
            inp = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).to(self._device)
            est = self._model(inp).squeeze(0).cpu().numpy()
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tracks = [
            est[i].astype(np.float32, copy=False)
            for i in range(est.shape[0])
            if float(np.sqrt(np.mean(est[i] * est[i]) + 1e-12)) >= MIN_TRACK_RMS
        ]
        return SeparationResult(tracks, ms)
