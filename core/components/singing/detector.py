import threading
from functools import cached_property
from pathlib import Path

import numpy as np

from core.utils import logging

log = logging.getLogger(__name__)

SINGING_MODEL = Path.home() / ".cache/stity_models/ced_tiny_int8.onnx"
SINGING_MODEL_URL = (
    "https://huggingface.co/k2-fsa/sherpa-onnx-ced-tiny-audio-tagging-2024-04-19/"
    "resolve/efe3a5cfad74e56598d855d055006903adc00e38/model.int8.onnx"
)
SR = 16000
SHORTEST_SEC = 0.5
CONTEXT_SEC = 3.0
LONGEST_SEC = 5.0
THREADS = 2
FFT = 512
HOP = 160
MELS = 64
TOP_DB = 120.0
SPEECH, SINGING = 0, 27


def judged_span(start: float, end: float) -> tuple[float, float]:
    """A short line is judged with what was heard just before it, a long one by its last seconds."""
    return max(0.0, end - min(max(end - start, CONTEXT_SEC), LONGEST_SEC)), end


def _mel_filters() -> np.ndarray:
    def to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    corners = 700.0 * (10.0 ** (np.linspace(0.0, to_mel(SR / 2), MELS + 2) / 2595.0) - 1.0)
    bins = np.linspace(0.0, SR / 2, FFT // 2 + 1)[:, None]
    widths = np.diff(corners)
    rising = (bins - corners[:-2]) / widths[:-1]
    falling = (corners[2:] - bins) / widths[1:]
    return np.maximum(0.0, np.minimum(rising, falling)).astype(np.float32)


FILTERS = _mel_filters()
WINDOW = np.hanning(FFT + 1)[:-1].astype(np.float32)


def log_mel(audio: np.ndarray) -> np.ndarray:
    padded = np.pad(audio, FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP]
    power = (np.abs(np.fft.rfft(frames * WINDOW, axis=1)) ** 2).astype(np.float32)
    bands = np.einsum("tf,fm->tm", power, FILTERS)
    decibels = 10.0 * np.log10(np.maximum(bands, 1e-10))
    return np.maximum(decibels, decibels.max() - TOP_DB).T.astype(np.float32)


class SingingDetector:
    def __init__(self, model_path: Path | None = None):
        self._model_path = model_path or SINGING_MODEL
        self._loading = threading.Lock()

    @cached_property
    def _net(self):
        if not self._model_path.is_file():
            log.warning("[SINGING] no model at %s: songs are treated as talk", self._model_path)
            return None
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = THREADS
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return ort.InferenceSession(
                str(self._model_path), options, providers=["CPUExecutionProvider"]
            )
        except Exception as e:  # noqa: BLE001
            log.warning("[SINGING] could not load %s, songs are treated as talk: %s", self._model_path, e)
            return None

    def load(self) -> None:
        with self._loading:
            self._net

    def score(self, audio: np.ndarray) -> float | None:
        """How much more the audio sounds like singing than like speech, from -1 to 1."""
        if len(audio) < SHORTEST_SEC * SR:
            return None
        self.load()
        if self._net is None:
            return None
        try:
            chances = self._net.run(None, {"feats": log_mel(audio)[None]})[0][0]
        except Exception as e:  # noqa: BLE001
            log.warning("[SINGING] could not judge a line: %s", e)
            return None
        return round(float(chances[SINGING] - chances[SPEECH]), 3)


detector = SingingDetector()
