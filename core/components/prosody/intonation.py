from dataclasses import dataclass
import math
import re
import time

import numpy as np

SR = 16000
MIN_F0_HZ = 65.0
MAX_F0_HZ = 380.0
AMBIGUOUS_KO_END = re.compile(r"(요|어|아|지|죠|냐|니|까|네|래|대|걸|나|가)[.。]?$")


@dataclass(frozen=True)
class IntonationResult:
    rising: bool
    slope_st_per_sec: float
    rise_st: float
    voiced_frames: int
    tail_f0_hz: float
    tag_hint: str
    latency_ms: float


def _frame_f0(frame: np.ndarray, sr: int) -> float | None:
    n = frame.size
    if n < 128:
        return None
    centered = frame - float(np.mean(frame))
    energy = float(np.dot(centered, centered))
    if energy <= 1e-7:
        return None
    min_lag = max(1, int(sr / MAX_F0_HZ))
    max_lag = min(n - 2, int(sr / MIN_F0_HZ))
    if max_lag <= min_lag:
        return None
    spec = np.fft.rfft(centered, n=1 << (n * 2 - 1).bit_length())
    acf = np.fft.irfft(spec * np.conj(spec))[: max_lag + 2]
    acf0 = float(acf[0])
    if acf0 <= 1e-9:
        return None
    seg = acf[min_lag : max_lag + 1] / acf0
    peak_idx = int(np.argmax(seg))
    if float(seg[peak_idx]) < 0.35:
        return None
    lag = min_lag + peak_idx
    if 0 < peak_idx < seg.size - 1:
        y0, y1, y2 = float(seg[peak_idx - 1]), float(seg[peak_idx]), float(seg[peak_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-7:
            lag += max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
    f0 = sr / lag
    return float(f0) if MIN_F0_HZ <= f0 <= MAX_F0_HZ else None


def is_ambiguous_korean_ending(text: str) -> bool:
    s = (text or "").strip()
    if not s or s.endswith("?") or s.endswith("？") or s.endswith("!") or s.endswith("！"):
        return False
    return bool(AMBIGUOUS_KO_END.search(s))


def detect_rising_intonation(
    audio: np.ndarray,
    *,
    sample_rate: int = SR,
    text: str = "",
    lang: str = "ko",
    snr_db: float = 20.0,
    speaker_f0_hz: float | None = None,
    tail_ms: float = 300.0,
    min_snr_db: float = 10.0,
    slope_threshold_st: float = 10.0,
    rise_threshold_st: float = 2.0,
) -> IntonationResult:
    t0 = time.perf_counter()
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < int(sample_rate * 0.12) or sample_rate <= 0:
        return IntonationResult(False, 0.0, 0.0, 0, 0.0, "", round((time.perf_counter() - t0) * 1000.0, 3))
    x = np.where(np.isfinite(x), x, 0.0)

    win = max(256, int(sample_rate * 0.032))
    hop = max(80, int(sample_rate * 0.012))
    tail_n = min(x.size, int(sample_rate * tail_ms / 1000.0))
    tail = x[-tail_n:]

    rms_vals = []
    frames = []
    for start in range(0, tail.size - win + 1, hop):
        fr = tail[start : start + win]
        rms_vals.append(float(np.sqrt(np.mean(fr * fr))))
        frames.append(fr)
    if not frames:
        return IntonationResult(False, 0.0, 0.0, 0, 0.0, "", round((time.perf_counter() - t0) * 1000.0, 3))

    max_rms = max(rms_vals)
    gate = max(0.008, max_rms * 0.25)
    ts = []
    f0s = []
    for idx, (fr, r) in enumerate(zip(frames, rms_vals)):
        if r < gate:
            continue
        f0 = _frame_f0(fr, sample_rate)
        if f0 is not None:
            ts.append(idx * hop / sample_rate)
            f0s.append(f0)

    if len(f0s) < 3:
        return IntonationResult(False, 0.0, 0.0, len(f0s), 0.0, "", round((time.perf_counter() - t0) * 1000.0, 3))

    f0_arr = np.asarray(f0s, dtype=np.float32)
    ref_hz = float(speaker_f0_hz) if (speaker_f0_hz and speaker_f0_hz > 50.0) else float(np.median(f0_arr))
    st = 12.0 * np.log2(np.maximum(f0_arr, 1.0) / max(ref_hz, 1.0))
    if st.size >= 3:
        st_smooth = np.array([float(np.median(st[max(0, i - 1) : min(st.size, i + 2)])) for i in range(st.size)], dtype=np.float32)
    else:
        st_smooth = st
    t_arr = np.asarray(ts, dtype=np.float32)
    t_centered = t_arr - float(np.mean(t_arr))
    denom = float(np.dot(t_centered, t_centered))
    slope = float(np.dot(t_centered, st_smooth - float(np.mean(st_smooth))) / denom) if denom > 1e-8 else 0.0
    head_med = float(np.median(st_smooth[: max(1, st_smooth.size // 3)]))
    end_med = float(np.median(st_smooth[-max(1, st_smooth.size // 3) :]))
    rise_st = end_med - head_med

    is_rising = (
        slope >= slope_threshold_st
        and rise_st >= rise_threshold_st
        and snr_db >= min_snr_db
    )
    ambiguous_ok = True if not text else ((lang or "ko").lower().startswith("ko") and is_ambiguous_korean_ending(text))
    tagged = is_rising and ambiguous_ok
    hint = "[rising_intonation]" if tagged else ""
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return IntonationResult(tagged, round(slope, 2), round(rise_st, 2), len(f0s), round(float(f0_arr[-1]), 1), hint, ms)
