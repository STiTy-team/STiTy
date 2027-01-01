from collections import deque
from dataclasses import dataclass
import math

import numpy as np

DEFAULT_SR = 16000
QUIET_VOICED_DBFS = -32.0
NOISY_SNR_DB = 8.0
CLIP_FRAC_ALERT = 0.005
SILENCE_RMS = 1e-5
MUTED_DBFS = -84.0


@dataclass(frozen=True)
class AcousticTelemetry:
    rms_db: float
    voiced_rms_db: float
    noise_floor_db: float
    snr_est_db: float
    clip_frac: float
    zcr: float
    speech_frac: float
    speech_rate_sps: float
    quiet_alert: bool
    noisy_alert: bool
    clipping_alert: bool
    coach_hint: str


class AcousticTelemetryBus:
    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SR,
        frame_ms: int = 20,
        quiet_dbfs: float = QUIET_VOICED_DBFS,
        noisy_snr_db: float = NOISY_SNR_DB,
        persist_chunks: int = 3,
    ):
        self.sample_rate = max(1, int(sample_rate))
        self.frame_ms = max(5, int(frame_ms))
        self.quiet_dbfs = float(quiet_dbfs)
        self.noisy_snr_db = float(noisy_snr_db)
        self.persist_chunks = max(1, int(persist_chunks))
        self._quiet_streak = 0
        self._noisy_streak = 0
        self._clip_streak = 0
        self._noise_hist: deque[float] = deque(maxlen=60)
        self._latest: AcousticTelemetry | None = None

    def reset(self) -> None:
        self._quiet_streak = 0
        self._noisy_streak = 0
        self._clip_streak = 0
        self._noise_hist.clear()
        self._latest = None

    @property
    def latest(self) -> AcousticTelemetry | None:
        return self._latest

    def _next_streak(self, streak: int, raised: bool) -> int:
        if raised:
            return min(streak + 1, 2 * self.persist_chunks)
        return max(0, streak - 1)

    def _estimate_rate(self, env: np.ndarray, hop_sec: float) -> float:
        if env.size < 8:
            return 0.0
        kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float32)
        smooth = np.convolve(env, kernel, mode="same")
        floor = max(0.004, float(np.percentile(smooth, 65)) * 0.6)
        peaks = 0
        last = -6
        for i in range(1, smooth.size - 1):
            if smooth[i] >= floor and smooth[i] >= smooth[i - 1] and smooth[i] > smooth[i + 1]:
                if i - last >= 5:
                    peaks += 1
                    last = i
        return round(float(max(0.0, min(9.0, peaks / max(0.25, env.size * hop_sec)))), 2)

    def observe(self, audio: np.ndarray, *, vad_active: bool | None = None) -> AcousticTelemetry:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            res = AcousticTelemetry(
                -96.0, -96.0, -96.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False, False, ""
            )
            self._latest = res
            return res

        x = np.where(np.isfinite(x), x, 0.0)
        rms_all = float(np.sqrt(np.mean(x * x)))
        rms_db = 20.0 * math.log10(max(rms_all, SILENCE_RMS))
        clip_frac = float(np.mean(np.abs(x) >= 0.99))
        zcr = float(np.mean(np.signbit(x[1:]) != np.signbit(x[:-1]))) if x.size > 1 else 0.0

        step = max(1, int(self.sample_rate * self.frame_ms / 1000))
        n_frames = x.size // step
        if n_frames == 0:
            voiced_db = rms_db if vad_active else -96.0
            noise_db = float(np.median(self._noise_hist)) if self._noise_hist else rms_db
            snr_db = max(0.0, voiced_db - noise_db)
            rate = 0.0
            speech_frac = 1.0 if vad_active else 0.0
        else:
            frames = x[: n_frames * step].reshape(n_frames, step)
            frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
            frame_db = 20.0 * np.log10(np.maximum(frame_rms, SILENCE_RMS))
            live_mask = frame_db > MUTED_DBFS
            if live_mask.any():
                live_db = frame_db[live_mask]
                p15_db = float(np.percentile(live_db, 15))
                if vad_active is False:
                    self._noise_hist.append(float(np.median(live_db)))
                else:
                    self._noise_hist.append(p15_db)
                noise_db = float(np.median(self._noise_hist))
            else:
                p15_db = -96.0
                noise_db = float(np.median(self._noise_hist)) if self._noise_hist else -96.0
            gate_lin = max(0.0025, 10.0 ** ((noise_db + 6.0) / 20.0))
            voiced_mask = frame_rms >= gate_lin
            if vad_active is True and not voiced_mask.any():
                voiced_mask = frame_rms >= max(0.0005, float(np.percentile(frame_rms, 60)))
            speech_frac = float(np.mean(voiced_mask))
            if voiced_mask.any():
                voiced_db = float(np.mean(frame_db[voiced_mask]))
                speech_p90_db = float(np.percentile(frame_db[voiced_mask], 90))
            else:
                voiced_db = noise_db
                speech_p90_db = p15_db
            snr_db = max(0.0, speech_p90_db - noise_db)
            rate = self._estimate_rate(frame_rms, self.frame_ms / 1000.0) if voiced_mask.any() else 0.0

        has_voice = bool(vad_active) if vad_active is not None else (speech_frac >= 0.15 and voiced_db > -65.0)
        is_quiet_now = has_voice and voiced_db < self.quiet_dbfs
        is_noisy_now = has_voice and snr_db < self.noisy_snr_db and noise_db > -48.0
        is_clip_now = clip_frac >= CLIP_FRAC_ALERT

        self._quiet_streak = self._next_streak(self._quiet_streak, is_quiet_now)
        self._noisy_streak = self._next_streak(self._noisy_streak, is_noisy_now)
        self._clip_streak = self._next_streak(self._clip_streak, is_clip_now)

        quiet_alert = self._quiet_streak >= self.persist_chunks
        noisy_alert = self._noisy_streak >= self.persist_chunks
        clipping_alert = self._clip_streak >= 1

        if clipping_alert:
            hint = "audio_clipping"
        elif quiet_alert:
            hint = "move_closer"
        elif noisy_alert:
            hint = "high_noise"
        else:
            hint = ""

        res = AcousticTelemetry(
            rms_db=round(rms_db, 2),
            voiced_rms_db=round(voiced_db, 2),
            noise_floor_db=round(noise_db, 2),
            snr_est_db=round(snr_db, 2),
            clip_frac=round(clip_frac, 5),
            zcr=round(zcr, 4),
            speech_frac=round(speech_frac, 3),
            speech_rate_sps=rate,
            quiet_alert=quiet_alert,
            noisy_alert=noisy_alert,
            clipping_alert=clipping_alert,
            coach_hint=hint,
        )
        self._latest = res
        return res


def vad_gated_quiet_level(
    audio: np.ndarray,
    *,
    vad_active: bool,
    voiced_rms_db: float,
    trigger_dbfs: float = QUIET_VOICED_DBFS,
    target_dbfs: float = -22.0,
    max_gain_db: float = 12.0,
    peak_ceiling: float = 0.89,
) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.size == 0 or not vad_active or voiced_rms_db >= trigger_dbfs or voiced_rms_db <= -65.0:
        return x
    gain_db = min(max_gain_db, max(0.0, target_dbfs - voiced_rms_db))
    if gain_db <= 0.5:
        return x
    gain = 10.0 ** (gain_db / 20.0)
    peak = float(np.max(np.abs(x)))
    if peak * gain > peak_ceiling and peak > 1e-6:
        gain = peak_ceiling / peak
    return np.clip(x * gain, -peak_ceiling, peak_ceiling).astype(np.float32, copy=False)
