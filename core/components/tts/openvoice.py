from pathlib import Path

import numpy as np

from .base import resample_audio

DEFAULT_OPENVOICE_DIR = Path.home() / ".cache/stity_models/tts/openvoice-v2"
OPENVOICE_REPO = "Hinotsuba/OpenVoice-ONNX-v2"
OPENVOICE_FILES = ("tone_extract.onnx", "tone_color.onnx")
OPENVOICE_SR = 22050
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
PAD_SIZE = (N_FFT - HOP_LENGTH) // 2
MAX_FRAMES = 32768


def linear_magnitude_spectrogram(audio: np.ndarray, sample_rate: int = OPENVOICE_SR) -> np.ndarray:
    x = resample_audio(audio, sample_rate, OPENVOICE_SR)
    if x.size < WIN_LENGTH:
        x = np.pad(x, (0, WIN_LENGTH - x.size))
    padded = np.pad(x, (PAD_SIZE, PAD_SIZE), mode="reflect")
    n_frames = 1 + (padded.size - WIN_LENGTH) // HOP_LENGTH
    if n_frames <= 0:
        return np.zeros((N_FFT // 2 + 1, 1), dtype=np.float32)
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, WIN_LENGTH),
        strides=(stride * HOP_LENGTH, stride),
    ).copy()
    idx = np.arange(WIN_LENGTH, dtype=np.float64)
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * idx / WIN_LENGTH)).astype(np.float32)
    spec = np.fft.rfft(frames * window, n=N_FFT, axis=1)
    mag = np.sqrt(spec.real * spec.real + spec.imag * spec.imag + 1e-6).astype(np.float32)
    return mag.T


class OpenVoiceV2Converter:
    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        num_threads: int = 4,
        tau: float = 0.3,
    ):
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_OPENVOICE_DIR
        self.num_threads = max(1, int(num_threads))
        self.tau = float(tau)
        self._extract = None
        self._convert = None
        self._speaker_tones: dict[str, np.ndarray] = {}

    def load(self) -> None:
        if self._extract is not None and self._convert is not None:
            return
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        self._extract = ort.InferenceSession(str(self.model_dir / "tone_extract.onnx"), opts, providers=providers)
        self._convert = ort.InferenceSession(str(self.model_dir / "tone_color.onnx"), opts, providers=providers)

    def extract_embedding(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        self.load()
        mag = linear_magnitude_spectrogram(audio, sample_rate)
        inp = mag.T[None, :, :].astype(np.float32, copy=False)
        emb = self._extract.run(None, {"input": inp})[0]
        return np.asarray(emb, dtype=np.float32).reshape(1, 256, 1)

    def get_or_extract_speaker(self, speaker_id: str, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if speaker_id and speaker_id in self._speaker_tones:
            return self._speaker_tones[speaker_id]
        emb = self.extract_embedding(audio, sample_rate)
        if speaker_id:
            if len(self._speaker_tones) >= 16:
                self._speaker_tones.pop(next(iter(self._speaker_tones)))
            self._speaker_tones[speaker_id] = emb
        return emb

    def clear_speakers(self, speaker_id: str = "") -> None:
        if speaker_id:
            self._speaker_tones.pop(speaker_id, None)
        else:
            self._speaker_tones.clear()

    def convert(
        self,
        src_audio: np.ndarray,
        src_sr: int,
        *,
        src_emb: np.ndarray,
        ref_audio: np.ndarray,
        ref_sr: int,
        speaker_id: str = "",
        tau: float | None = None,
    ) -> tuple[np.ndarray, int]:
        self.load()
        dest_emb = self.get_or_extract_speaker(speaker_id, ref_audio, ref_sr)
        mag = linear_magnitude_spectrogram(src_audio, src_sr)
        if mag.shape[1] > MAX_FRAMES:
            mag = mag[:, :MAX_FRAMES]
        frames = mag.shape[1]
        tau_val = np.array([self.tau if tau is None else float(tau)], dtype=np.float32)
        out = self._convert.run(
            None,
            {
                "audio": mag[None, :, :].astype(np.float32, copy=False),
                "audio_length": np.array([frames], dtype=np.int64),
                "src_tone": src_emb.astype(np.float32, copy=False),
                "dest_tone": dest_emb.astype(np.float32, copy=False),
                "tau": tau_val,
            },
        )[0]
        wav = np.asarray(out, dtype=np.float32).reshape(-1)
        return wav, OPENVOICE_SR

    def close(self) -> None:
        self._extract = None
        self._convert = None
        self._speaker_tones.clear()
