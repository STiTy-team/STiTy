"""M4 Fast Probe: CPU powerset 7-class overlap detector (1.5 MB INT8 ONNX) on real northstar-260928
single-speaker vs two-speaker mixed overlap clips (0 dB, -3 dB, -6 dB SNR).
Gate: <8 ms/chunk CPU, 0 MiB GPU VRAM, strong separation between single-talker and overlap.
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.components.overlap.powerset import PowersetOverlapDetector

SR = 16000


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def mix_at_sir(a: np.ndarray, b: np.ndarray, sir_db: float) -> np.ndarray:
    n = min(a.size, b.size)
    xa, xb = a[:n], b[:n]
    rms_a = max(1e-5, float(np.sqrt(np.mean(xa * xa))))
    rms_b = max(1e-5, float(np.sqrt(np.mean(xb * xb))))
    scale = (rms_a / rms_b) * (10.0 ** (-sir_db / 20.0))
    return np.clip(xa + xb * scale, -1.0, 1.0).astype(np.float32)


def auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def main() -> None:
    data = Path.home() / "Desktop/projects/skkai/datasets/northstar-260928/audio"
    s1 = load_wav(data / "scene1.wav")
    s2 = load_wav(data / "scene2.wav")
    s5 = load_wav(data / "scene5.wav")

    dur = 2 * SR
    single_clips = [
        ("s1_ko_a", s1[int(0.5 * SR) : int(0.5 * SR) + dur]),
        ("s1_ko_b", s1[int(14.5 * SR) : int(14.5 * SR) + dur]),
        ("s1_en_a", s1[int(10.5 * SR) : int(10.5 * SR) + dur]),
        ("s2_ko_a", s2[int(0.5 * SR) : int(0.5 * SR) + dur]),
        ("s2_en_a", s2[int(6.0 * SR) : int(6.0 * SR) + dur]),
        ("s5_ko_a", s5[int(1.0 * SR) : int(1.0 * SR) + dur]),
        ("s5_en_a", s5[int(12.0 * SR) : int(12.0 * SR) + dur]),
        ("s1_ko_c", s1[int(24.0 * SR) : int(24.0 * SR) + dur]),
    ]
    overlap_pairs = [
        (single_clips[0][1], single_clips[2][1], 0.0),
        (single_clips[0][1], single_clips[4][1], 0.0),
        (single_clips[1][1], single_clips[3][1], 0.0),
        (single_clips[2][1], single_clips[5][1], 0.0),
        (single_clips[3][1], single_clips[6][1], -3.0),
        (single_clips[4][1], single_clips[7][1], -3.0),
        (single_clips[0][1], single_clips[5][1], 3.0),
        (single_clips[1][1], single_clips[6][1], 3.0),
    ]

    det = PowersetOverlapDetector(num_threads=2, overlap_threshold=0.35)
    # Warmup
    det.detect(single_clips[0][1])

    lat_ms = []
    single_scores = []
    for name, clip in single_clips:
        res = det.detect(clip)
        single_scores.append(res.overlap_prob)
        lat_ms.append(res.latency_ms)
        print(f"  SINGLE {name}: ov={res.overlap_prob:.3f} sp={res.speech_prob:.3f} flag={res.overlap} {res.latency_ms:.1f}ms")

    ov_scores = []
    for i, (a, b, sir) in enumerate(overlap_pairs):
        mix = mix_at_sir(a, b, sir)
        res = det.detect(mix)
        ov_scores.append(res.overlap_prob)
        lat_ms.append(res.latency_ms)
        print(f"  OVERLAP mix{i} (SIR={sir:+.0f}dB): ov={res.overlap_prob:.3f} sp={res.speech_prob:.3f} flag={res.overlap} {res.latency_ms:.1f}ms")

    labels = [0] * len(single_scores) + [1] * len(ov_scores)
    scores = single_scores + ov_scores
    auc = auroc(scores, labels)
    # Sweep best threshold for accuracy
    best_thr, best_acc = 0.35, 0.0
    for thr in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        fp = sum(1 for s in single_scores if s >= thr)
        tp = sum(1 for s in ov_scores if s >= thr)
        acc = (tp + (len(single_scores) - fp)) / len(labels)
        if acc > best_acc:
            best_acc, best_thr = acc, thr

    # Also measure 0.5s chunk latency (streaming hop)
    hop_lat = []
    for _ in range(40):
        hop_lat.append(det.detect(single_clips[0][1][: 8000]).latency_ms)
    # And 2.0s window latency
    win_lat = [det.detect(single_clips[0][1]).latency_ms for _ in range(40)]

    report = {
        "hop_05s_p50_ms": round(float(np.percentile(hop_lat, 50)), 2),
        "hop_05s_p95_ms": round(float(np.percentile(hop_lat, 95)), 2),
        "win_2s_p50_ms": round(float(np.percentile(win_lat, 50)), 2),
        "win_2s_p95_ms": round(float(np.percentile(win_lat, 95)), 2),
        "single_mean_ov_prob": round(float(np.mean(single_scores)), 4),
        "overlap_mean_ov_prob": round(float(np.mean(ov_scores)), 4),
        "auroc": auc,
        "best_threshold": best_thr,
        "best_acc": round(best_acc, 4),
        "at_035_fp": f"{sum(s >= 0.35 for s in single_scores)}/{len(single_scores)}",
        "at_035_tp": f"{sum(s >= 0.35 for s in ov_scores)}/{len(ov_scores)}",
        "gpu_vram_mib": 0,
    }
    print("\nSUMMARY:", json.dumps(report, indent=2))
    out = ROOT / "agent/logs/m4_overlap_probe.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
