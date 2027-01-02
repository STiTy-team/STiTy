import logging
import math
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SR = 16000
DEFAULT_SPEAKER_MODEL = Path.home() / ".cache/stity_models/campplus_zh_en_16k.onnx"
SPEAKER_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)
MIN_VOICED_SEC = 0.5
MAX_EMBED_SEC = 3.0
MATCH_LIKENESS = 0.38
NEW_SPEAKER_LIKENESS = 0.30
LEARN_LIKENESS_ABOVE_MATCH = 0.06
MAX_VOICES = 30


def voiced_slice(
    audio: np.ndarray,
    *,
    sr: int = SR,
    frame_ms: int = 20,
    rms_thresh: float = 0.01,
) -> np.ndarray:
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    step = max(1, int(sr * frame_ms / 1000))
    n_frames = len(audio) // step
    if n_frames == 0:
        finite = np.isfinite(audio)
        return audio[finite].astype(np.float32, copy=False) if finite.all() else np.zeros(0, dtype=np.float32)
    frames = audio[: n_frames * step].reshape(n_frames, step)
    finite_rows = np.isfinite(frames).all(axis=1)
    if not finite_rows.any():
        return np.zeros(0, dtype=np.float32)
    valid = frames[finite_rows]
    rms = np.sqrt(np.mean(valid * valid, axis=1))
    floor = float(np.percentile(rms, 15))
    peak = float(np.percentile(rms, 95))
    if peak < 0.0025:
        return np.zeros(0, dtype=np.float32)
    if peak < 0.025 and peak < 1.8 * floor:
        return np.zeros(0, dtype=np.float32)
    eff_thresh = rms_thresh if peak >= rms_thresh else max(0.0025, 2.2 * floor, 0.30 * peak)
    keep = valid[rms >= eff_thresh]
    if keep.size == 0:
        return np.zeros(0, dtype=np.float32)
    return keep.reshape(-1).astype(np.float32, copy=False)


def apply_language_prior(
    logprobs: dict[str, float],
    lang_counts: dict[str, int],
    weight: float,
) -> dict[str, float]:
    if weight <= 0.0 or not lang_counts or not logprobs:
        return dict(logprobs)
    total = sum(lang_counts.values())
    if total <= 0:
        return dict(logprobs)
    alpha = 0.1
    denom = 1.0 + alpha * max(len(logprobs), 1)
    return {
        lang: score + weight * math.log((lang_counts.get(lang, 0) / total + alpha) / denom)
        for lang, score in logprobs.items()
    }


def logprob_margin(logprobs: dict[str, float], languages: list[str] | None = None) -> float:
    vals = [logprobs[k] for k in languages if k in logprobs] if languages else list(logprobs.values())
    if len(vals) < 2:
        return 0.0
    vals.sort()
    return float(vals[-1] - vals[-2])


class CamPlusEmbedder:
    def __init__(self, model_path: str | Path | None = None, *, num_threads: int = 2):
        self.model_path = Path(model_path) if model_path else DEFAULT_SPEAKER_MODEL
        self.num_threads = max(1, int(num_threads))
        self._lock = threading.Lock()
        self._net = None
        self._input_name = ""
        self._failed = False

    def _ensure_loaded(self) -> bool:
        if self._net is not None:
            return True
        if self._failed:
            return False
        with self._lock:
            if self._net is not None:
                return True
            if self._failed:
                return False
            if not self.model_path.is_file():
                log.warning("[SPEAKER-EMBED] model missing at %s; disabling diarization", self.model_path)
                self._failed = True
                return False
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.num_threads
                opts.inter_op_num_threads = 1
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                net = ort.InferenceSession(
                    str(self.model_path), opts, providers=["CPUExecutionProvider"]
                )
                self._input_name = net.get_inputs()[0].name
                self._net = net
                return True
            except Exception as e:
                log.warning("[SPEAKER-EMBED] failed to load %s: %s", self.model_path, e)
                self._failed = True
                return False

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        if not self._ensure_loaded():
            return None
        voiced = voiced_slice(audio)
        if len(voiced) < int(MIN_VOICED_SEC * SR):
            return None
        max_samples = int(MAX_EMBED_SEC * SR)
        if len(voiced) > max_samples:
            voiced = voiced[-max_samples:]
        try:
            import torch
            import torchaudio.compliance.kaldi as kaldi

            fbank = kaldi.fbank(
                torch.from_numpy(voiced)[None] * 32768.0,
                num_mel_bins=80,
                sample_frequency=SR,
                dither=0.0,
            )
            fbank = (fbank - fbank.mean(0)).numpy()[None].astype(np.float32, copy=False)
            with self._lock:
                vec = self._net.run(None, {self._input_name: fbank})[0][0]
        except Exception as e:
            log.warning("[SPEAKER-EMBED] inference failed: %s", e)
            return None
        if not np.isfinite(vec).all():
            return None
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8 or not math.isfinite(norm):
            return None
        return (vec / norm).astype(np.float32, copy=False)


def _normalize_vector(vec: np.ndarray | None) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8 or not math.isfinite(norm):
        return None
    return (arr / norm).astype(np.float32, copy=False)


@dataclass
class _SpeakerEntry:
    label: str
    centroid_sum: np.ndarray
    count: int = 1
    langs: Counter = field(default_factory=Counter)

    @property
    def unit(self) -> np.ndarray:
        norm = float(np.linalg.norm(self.centroid_sum))
        if norm <= 1e-8 or not math.isfinite(norm):
            return self.centroid_sum
        return self.centroid_sum / norm


class OnlineSpeakerTracker:
    def __init__(
        self,
        embedder: CamPlusEmbedder | None = None,
        *,
        threshold: float = MATCH_LIKENESS,
        new_threshold: float | None = None,
        max_speakers: int = MAX_VOICES,
        learn_margin: float = 4.0,
    ):
        self.embedder = embedder
        self.threshold = float(threshold)
        self.new_threshold = (
            min(self.threshold, NEW_SPEAKER_LIKENESS) if new_threshold is None else float(new_threshold)
        )
        self.max_speakers = max(1, int(max_speakers))
        self.learn_margin = float(learn_margin)
        self._entries: list[_SpeakerEntry] = []
        self.last_scores: list[float] = []

    def reset(
        self,
        *,
        threshold: float | None = None,
        new_threshold: float | None = None,
        max_speakers: int | None = None,
        learn_margin: float | None = None,
    ) -> None:
        if threshold is not None:
            self.threshold = float(threshold)
            if new_threshold is None:
                self.new_threshold = min(self.threshold, NEW_SPEAKER_LIKENESS)
        if new_threshold is not None:
            self.new_threshold = float(new_threshold)
        if max_speakers is not None:
            self.max_speakers = max(1, int(max_speakers))
        if learn_margin is not None:
            self.learn_margin = float(learn_margin)
        self._entries = []
        self.last_scores = []

    @property
    def speaker_count(self) -> int:
        return len(self._entries)

    def _best_match(self, vec: np.ndarray) -> tuple[_SpeakerEntry | None, float]:
        if not self._entries:
            return None, -1.0
        best_entry = None
        best_sim = -1.0
        for entry in self._entries:
            sim = float(np.dot(entry.unit, vec))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry
        return best_entry, best_sim

    def _two_best_scores(self, vec: np.ndarray) -> list[float]:
        scores = sorted((float(np.dot(e.unit, vec)) for e in self._entries), reverse=True)
        return [round(score, 3) for score in scores[:2]]

    def match_vector(self, vec: np.ndarray | None) -> tuple[str, dict[str, int]]:
        unit = _normalize_vector(vec)
        if unit is None:
            return "", {}
        entry, sim = self._best_match(unit)
        if entry is None or sim < self.threshold:
            return "", {}
        return entry.label, dict(entry.langs)

    def assign_vector(
        self,
        vec: np.ndarray | None,
        *,
        lang: str = "",
        lang_margin: float = 0.0,
        learn: bool = True,
    ) -> str:
        unit = _normalize_vector(vec)
        if unit is None:
            self.last_scores = []
            return ""
        self.last_scores = self._two_best_scores(unit)
        entry, sim = self._best_match(unit)
        matched = False
        if entry is not None and sim >= self.threshold:
            matched = True
            if learn and sim >= self.threshold + LEARN_LIKENESS_ABOVE_MATCH:
                entry.centroid_sum = entry.centroid_sum + unit
                entry.count += 1
        elif entry is not None and sim >= self.new_threshold:
            return entry.label
        elif learn and len(self._entries) < self.max_speakers:
            entry = _SpeakerEntry(
                label=f"Speaker {len(self._entries) + 1}",
                centroid_sum=unit.copy(),
            )
            self._entries.append(entry)
            matched = True
        else:
            return ""
        if learn and matched and lang and lang_margin >= self.learn_margin:
            entry.langs[lang] += 1
        return entry.label

    def embed_audio(self, audio: np.ndarray) -> np.ndarray | None:
        if self.embedder is None:
            return None
        return self.embedder.embed(audio)

    def score_logprobs(
        self,
        vec: np.ndarray | None,
        logprobs: dict[str, float],
        weight: float,
    ) -> tuple[dict[str, float], str]:
        label, counts = self.match_vector(vec)
        if not label or weight <= 0.0:
            return dict(logprobs), label
        return apply_language_prior(logprobs, counts, weight), label
