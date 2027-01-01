from collections import deque
from dataclasses import dataclass
import math

import numpy as np

DEFAULT_SR = 16000
MIN_F0_HZ = 65.0
MAX_F0_HZ = 380.0
QUIET_RMS = 0.012
RAISED_RMS = 0.03
FAINTEST_RMS = 0.001
MIN_SPEECH_OVER_NOISE = 2.5


@dataclass(frozen=True)
class SpeakerAcousticProfile:
    f0_median_hz: float
    f0_spread_hz: float
    spectral_centroid_hz: float
    rolloff85_hz: float
    speech_rate_sps: float
    voiced_sec: float
    gender_score: float
    age_proxy: float
    timbre_brightness: float


def _estimate_frame_f0(frame: np.ndarray, sr: int) -> float | None:
    n = frame.size
    max_lag = min(n // 2, int(sr / MIN_F0_HZ))
    min_lag = max(2, int(sr / MAX_F0_HZ))
    if n < 128 or max_lag <= min_lag:
        return None
    x = frame.astype(np.float64) - float(np.mean(frame))
    if float(np.dot(x, x)) <= 1e-7:
        return None
    w_len = n - max_lag
    if w_len < 64:
        return None
    x1 = x[:w_len]
    fft_n = 1 << (n + w_len - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(x, fft_n) * np.conj(np.fft.rfft(x1, fft_n)), fft_n)[: max_lag + 1]
    e1 = float(np.dot(x1, x1))
    cs = np.concatenate(([0.0], np.cumsum(x * x)))
    e2 = cs[w_len : w_len + max_lag + 1] - cs[: max_lag + 1]
    diff = np.maximum(0.0, e1 + e2 - 2.0 * corr)
    cmndf = np.ones_like(diff)
    running = 0.0
    for tau in range(1, max_lag + 1):
        running += diff[tau]
        cmndf[tau] = diff[tau] * tau / running if running > 1e-12 else 1.0
    tau = min_lag
    found: float | None = None
    while tau < max_lag:
        if cmndf[tau] < 0.15:
            while tau + 1 < max_lag and cmndf[tau + 1] < cmndf[tau]:
                tau += 1
            found = float(tau)
            break
        tau += 1
    if found is None:
        sub = cmndf[min_lag : max_lag + 1]
        best = int(np.argmin(sub))
        if sub[best] > 0.30:
            return None
        found = float(min_lag + best)
    idx = int(found)
    if 1 <= idx < max_lag:
        y0, y1, y2 = float(cmndf[idx - 1]), float(cmndf[idx]), float(cmndf[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            found = found + max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
    f0 = sr / found
    return float(f0) if MIN_F0_HZ <= f0 <= MAX_F0_HZ else None


def _estimate_speech_rate(audio: np.ndarray, sr: int) -> float:
    hop = max(1, int(sr * 0.02))
    n_frames = audio.size // hop
    if n_frames < 8:
        return 3.5
    frames = audio[: n_frames * hop].reshape(n_frames, hop)
    env = np.sqrt(np.mean(frames * frames, axis=1))
    kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float32)
    smooth = np.convolve(env, kernel, mode="same")
    peak_floor = max(0.008, float(np.percentile(smooth, 65)) * 0.65)
    peaks = 0
    last_peak = -6
    for i in range(1, smooth.size - 1):
        if smooth[i] >= peak_floor and smooth[i] >= smooth[i - 1] and smooth[i] > smooth[i + 1]:
            if i - last_peak >= 5:
                peaks += 1
                last_peak = i
    dur_sec = max(0.25, n_frames * hop / sr)
    return float(max(1.5, min(8.0, peaks / dur_sec)))


def extract_voice_profile(audio: np.ndarray, sample_rate: int = DEFAULT_SR) -> SpeakerAcousticProfile:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0 or sample_rate <= 0:
        return SpeakerAcousticProfile(165.0, 25.0, 1400.0, 2800.0, 3.8, 0.0, 0.0, 0.5, 0.5)
    x = np.where(np.isfinite(x), x, 0.0)
    win = max(256, int(sample_rate * 0.05))
    hop = max(128, int(sample_rate * 0.02))
    if x.size < win:
        return SpeakerAcousticProfile(165.0, 25.0, 1400.0, 2800.0, 3.8, 0.0, 0.0, 0.5, 0.5)

    rms_vals = []
    frames = []
    for start in range(0, x.size - win + 1, hop):
        fr = x[start : start + win]
        rms_vals.append(float(np.sqrt(np.mean(fr * fr))))
        frames.append(fr)
    rms_arr = np.asarray(rms_vals, dtype=np.float32)
    p90 = float(np.percentile(rms_arr, 90))
    speech_over_noise = p90 / max(1e-9, float(np.percentile(rms_arr, 10)))
    if FAINTEST_RMS <= p90 < QUIET_RMS and speech_over_noise >= MIN_SPEECH_OVER_NOISE:
        return extract_voice_profile(np.clip(x * (RAISED_RMS / p90), -1.0, 1.0), sample_rate)
    if p90 < 0.008:
        return SpeakerAcousticProfile(165.0, 25.0, 1400.0, 2800.0, 3.8, 0.0, 0.0, 0.5, 0.5)
    p20 = float(np.percentile(rms_arr, 20))
    p50 = float(np.percentile(rms_arr, 50))
    thresh = max(0.008, min(p20 * 1.8, p50 * 0.6))
    voiced = [fr for fr, r in zip(frames, rms_arr) if r >= thresh]
    voiced_sec = len(voiced) * hop / sample_rate
    if not voiced:
        return SpeakerAcousticProfile(165.0, 25.0, 1400.0, 2800.0, 3.8, 0.0, 0.0, 0.5, 0.5)

    f0s = []
    centroids = []
    rolloffs = []
    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, d=1.0 / sample_rate)
    for fr in voiced:
        f0 = _estimate_frame_f0(fr, sample_rate)
        if f0 is not None:
            f0s.append(f0)
        mag = np.abs(np.fft.rfft(fr * hann))
        mag_sum = float(np.sum(mag))
        if mag_sum > 1e-7:
            centroids.append(float(np.sum(freqs * mag) / mag_sum))
            csum = np.cumsum(mag)
            idx = int(np.searchsorted(csum, 0.85 * mag_sum))
            rolloffs.append(float(freqs[min(idx, freqs.size - 1)]))

    f0_med = float(np.median(f0s)) if f0s else 165.0
    if len(f0s) >= 4:
        f0_spread = float(np.percentile(f0s, 75) - np.percentile(f0s, 25))
    else:
        f0_spread = 25.0
    centroid = float(np.median(centroids)) if centroids else 1400.0
    rolloff = float(np.median(rolloffs)) if rolloffs else 2800.0
    rate = _estimate_speech_rate(np.concatenate([fr[:hop] for fr in voiced]), sample_rate)

    f0_norm = (f0_med - 165.0) / 45.0
    cent_norm = (centroid - 1450.0) / 600.0
    gender_score = math.tanh(0.95 * f0_norm + 0.20 * cent_norm)
    brightness = max(0.0, min(1.0, (centroid - 800.0) / 2000.0))
    spread_norm = max(0.0, min(1.0, f0_spread / 70.0))
    age_proxy = max(0.0, min(1.0, 1.0 - (0.6 * brightness + 0.4 * spread_norm)))

    return SpeakerAcousticProfile(
        f0_median_hz=round(f0_med, 2),
        f0_spread_hz=round(f0_spread, 2),
        spectral_centroid_hz=round(centroid, 1),
        rolloff85_hz=round(rolloff, 1),
        speech_rate_sps=round(rate, 2),
        voiced_sec=round(voiced_sec, 2),
        gender_score=round(gender_score, 4),
        age_proxy=round(age_proxy, 4),
        timbre_brightness=round(brightness, 4),
    )


def select_preset_weights(
    profile: SpeakerAcousticProfile,
    male_names: list[str],
    female_names: list[str],
    *,
    temperature: float = 0.35,
    taken: set[str] | None = None,
) -> dict[str, float]:
    if not male_names and not female_names:
        return {}
    if profile.gender_score >= 0.0 and female_names:
        pool = list(female_names)
        base_anchor = max(0.0, min(1.0, (profile.f0_median_hz - 170.0) / 110.0))
    elif male_names:
        pool = list(male_names)
        base_anchor = max(0.0, min(1.0, (profile.f0_median_hz - 85.0) / 85.0))
    else:
        pool = list(female_names)
        base_anchor = max(0.0, min(1.0, (profile.f0_median_hz - 170.0) / 110.0))

    target_pos = max(0.0, min(1.0, 0.55 * base_anchor + 0.45 * profile.timbre_brightness))
    if len(pool) == 1:
        return {pool[0]: 1.0}
    anchors = [i / (len(pool) - 1) for i in range(len(pool))]
    temp = max(0.08, float(temperature))
    logits = [-((target_pos - a) ** 2) / (2.0 * temp * temp) for a in anchors]
    if taken:
        free = [i for i, name in enumerate(pool) if name not in taken]
        if free:
            primary_idx = max(free, key=lambda i: logits[i])
            primary = pool[primary_idx]
            others = [i for i in range(len(pool)) if i != primary_idx]
            secondary_idx = max(others, key=lambda i: logits[i])
            return {primary: 0.78, pool[secondary_idx]: 0.22}
    max_l = max(logits)
    exps = [math.exp(l - max_l) for l in logits]
    denom = sum(exps)
    weights = {name: e / denom for name, e in zip(pool, exps)}
    ranked = sorted(weights.items(), key=lambda kv: -kv[1])[:2]
    top_sum = sum(w for _, w in ranked)
    return {k: round(w / top_sum, 4) for k, w in ranked}


def blend_style_vectors(
    styles: dict[str, tuple[np.ndarray, np.ndarray]],
    weights: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    if not weights:
        first_key = next(iter(styles))
        ttl, dp = styles[first_key]
        return ttl.copy(), dp.copy()
    ttl_acc = None
    dp_acc = None
    total = 0.0
    for name, w in weights.items():
        if name not in styles or w <= 0.0:
            continue
        ttl, dp = styles[name]
        if ttl_acc is None:
            ttl_acc = w * ttl.astype(np.float32)
            dp_acc = w * dp.astype(np.float32)
        else:
            ttl_acc = ttl_acc + w * ttl.astype(np.float32)
            dp_acc = dp_acc + w * dp.astype(np.float32)
        total += w
    if ttl_acc is None or total <= 0.0:
        first_key = next(iter(styles))
        ttl, dp = styles[first_key]
        return ttl.copy(), dp.copy()
    return (ttl_acc / total).astype(np.float32), (dp_acc / total).astype(np.float32)


class EphemeralVoiceBuffer:
    def __init__(self, *, sample_rate: int = DEFAULT_SR, max_sec: float = 6.0, max_speakers: int = 8):
        self.sample_rate = int(sample_rate)
        self.max_samples = max(1, int(sample_rate * max_sec))
        self.max_speakers = max(1, int(max_speakers))
        self._clips: dict[str, deque[np.ndarray]] = {}
        self._totals: dict[str, int] = {}

    def push(self, speaker_id: str, audio: np.ndarray) -> None:
        if not speaker_id:
            return
        x = np.asarray(audio, dtype=np.float32).reshape(-1)[-self.max_samples :]
        if x.size == 0:
            return
        if speaker_id not in self._clips:
            if len(self._clips) >= self.max_speakers:
                oldest = next(iter(self._clips))
                self._clips.pop(oldest, None)
                self._totals.pop(oldest, None)
            self._clips[speaker_id] = deque()
            self._totals[speaker_id] = 0
        q = self._clips[speaker_id]
        q.append(x.copy())
        self._totals[speaker_id] += x.size
        while self._totals[speaker_id] > self.max_samples and q:
            dropped = q.popleft()
            self._totals[speaker_id] -= dropped.size

    def get_clip(self, speaker_id: str, *, min_sec: float = 2.0) -> np.ndarray | None:
        q = self._clips.get(speaker_id)
        if not q:
            return None
        total = self._totals.get(speaker_id, 0)
        if total < int(self.sample_rate * min_sec):
            return None
        return np.concatenate(list(q)).astype(np.float32, copy=False)

    def seconds(self, speaker_id: str) -> float:
        return self._totals.get(speaker_id, 0) / self.sample_rate

    def clear(self, speaker_id: str | None = None) -> None:
        if speaker_id is None:
            self._clips.clear()
            self._totals.clear()
        else:
            self._clips.pop(speaker_id, None)
            self._totals.pop(speaker_id, None)
