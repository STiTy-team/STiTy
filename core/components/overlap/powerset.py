from dataclasses import dataclass
from pathlib import Path
import threading
import time

import numpy as np

DEFAULT_OVERLAP_MODEL = (
    Path.home()
    / ".cache/stity_models/overlap/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"
)
OVERLAP_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
SR = 16000
MIN_SAMPLES = 3200
MAX_WINDOW_SAMPLES = 160000
OVERLAP_CLASSES = (4, 5, 6)
SHORT_BACKCHANNELS = frozenset({
    "네", "예", "응", "어", "아", "음", "아니", "아니요", "맞아", "맞아요",
    "no", "yes", "yeah", "yep", "yup", "ok", "okay", "right", "sure", "mm",
    "hmm", "uh", "はい", "うん", "いいえ", "嗯", "对", "是",
})


@dataclass(frozen=True)
class OverlapEstimate:
    overlap_prob: float
    speech_prob: float
    silence_prob: float
    active_speakers_est: int
    overlap: bool
    freeze_speaker_prior: bool
    hold_cut: bool
    latency_ms: float


def should_protect_backchannel(text: str, overlap: bool) -> bool:
    if not overlap:
        return False
    norm = (text or "").strip().strip(".,!?…~;:\"'“”‘’()[]").lower()
    return norm in SHORT_BACKCHANNELS


def _to_probs(logits: np.ndarray) -> np.ndarray:
    if logits.size == 0:
        return logits
    if float(np.max(logits)) <= 0.001 and float(np.min(logits)) < -0.5:
        return np.exp(logits).astype(np.float32, copy=False)
    if float(np.min(logits)) >= -1e-4 and float(np.max(logits)) <= 1.001:
        row_sum = np.sum(logits, axis=-1, keepdims=True)
        if np.allclose(row_sum, 1.0, atol=0.05):
            return logits.astype(np.float32, copy=False)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-8)).astype(np.float32, copy=False)


class PowersetOverlapDetector:
    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        num_threads: int = 2,
        overlap_threshold: float = 0.25,
        tail_frames_sec: float = 4.0,
    ):
        self.model_path = Path(model_path) if model_path else DEFAULT_OVERLAP_MODEL
        self.num_threads = max(1, int(num_threads))
        self.overlap_threshold = float(overlap_threshold)
        self.tail_frames_sec = float(tail_frames_sec)
        self._lock = threading.Lock()
        self._net = None
        self._input_name = "x"
        self._failed = False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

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
                self._failed = True
                return False
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.num_threads
                opts.inter_op_num_threads = 1
                opts.enable_cpu_mem_arena = False
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
                net = ort.InferenceSession(
                    str(self.model_path), opts, providers=["CPUExecutionProvider"]
                )
                self._input_name = net.get_inputs()[0].name
                self._net = net
                return True
            except Exception:
                self._failed = True
                return False

    def detect(
        self,
        audio: np.ndarray,
        *,
        sample_rate: int = SR,
        tail_sec: float | None = None,
    ) -> OverlapEstimate:
        if sample_rate != SR or audio.size < MIN_SAMPLES or not self._ensure_loaded():
            return OverlapEstimate(0.0, 0.0, 1.0, 0, False, False, False, 0.0)
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        x = np.where(np.isfinite(x), x, 0.0)
        if x.size > MAX_WINDOW_SAMPLES:
            x = x[-MAX_WINDOW_SAMPLES:]
        inp = x[None, None, :]
        t0 = time.perf_counter()
        with self._lock:
            out = self._net.run(None, {self._input_name: inp})[0]
        ms = (time.perf_counter() - t0) * 1000.0
        probs = _to_probs(out[0])
        if probs.shape[0] == 0 or probs.shape[1] < 7:
            return OverlapEstimate(0.0, 0.0, 1.0, 0, False, False, False, round(ms, 2))

        eff_tail = self.tail_frames_sec if tail_sec is None else float(tail_sec)
        n_frames = probs.shape[0]
        dur_sec = max(0.05, x.size / SR)
        fps = n_frames / dur_sec
        keep = max(1, min(n_frames, int(round(eff_tail * fps))))
        tail = probs[-keep:]

        silence_p = float(np.mean(tail[:, 0]))
        speech_p = float(1.0 - silence_p)
        overlap_per_frame = np.sum(tail[:, OVERLAP_CLASSES], axis=1)
        eff_score = float(np.percentile(overlap_per_frame, 90))
        is_overlap = eff_score >= self.overlap_threshold
        active_spk = 0 if speech_p < 0.2 else (2 if is_overlap else 1)

        return OverlapEstimate(
            overlap_prob=round(min(1.0, eff_score), 4),
            speech_prob=round(max(0.0, min(1.0, speech_p)), 4),
            silence_prob=round(max(0.0, min(1.0, silence_p)), 4),
            active_speakers_est=active_spk,
            overlap=is_overlap,
            freeze_speaker_prior=is_overlap,
            hold_cut=bool(overlap_per_frame[-min(keep, 6) :].mean() >= self.overlap_threshold),
            latency_ms=round(ms, 2),
        )
