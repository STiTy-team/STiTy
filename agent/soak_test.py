"""M14 Full-Stack CPU/ONNX Soak Harness (configurable duration; default 60s quick check, --duration-sec 1200 for 20-min soak).

Exercises all CPU layers simultaneously without GPU/API spend:
  - M3 AcousticTelemetryBus (200 ms chunks)
  - M4 PowersetOverlapDetector (1.5 MB INT8 ONNX, 0.5 s hops)
  - M5 ThreeClueEchoFusion (signal + CAM++ + text)
  - M6 Korean F0 question-intonation detector
  - M7 Phonetically-gated top-2 glossary retrieval
  - M8 Beam divergence classifier
  - M9 Monotonic risk policy & reversibility ladder
  - M10 SpokenTextLedger
  - M13 MeetingCopilotSidecar
  - M14 Prometheus /metrics waterfall renderer
Tracks RSS memory growth (leak check), p50/p95 stage latencies, and zero exceptions.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))

from core.components.echo.fusion import ThreeClueEchoFusion
from core.components.overlap.powerset import PowersetOverlapDetector
from core.components.prosody.intonation import detect_rising_intonation
from core.components.telemetry.acoustic import AcousticTelemetryBus
from core.components.translation.glossary_gate import select_glossary_terms
from core.pipeline.divergence import classify_divergence
from core.pipeline.risk_policy import MonotonicRiskPolicy, signals_from_raw
from core.pipeline.spoken_ledger import SpokenTextLedger
from app.services.copilot import CopilotTurn, MeetingCopilotSidecar
from app.services.metrics import WaterfallMetrics


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-sec", type=float, default=20.0)
    ap.add_argument("--out", default="agent/logs/m14_soak.json")
    args = ap.parse_args()

    sr = 16000
    t_arr = np.arange(sr // 2, dtype=np.float32) / sr
    chunk = (0.12 * np.sin(2 * np.pi * 180.0 * t_arr) + 0.05 * np.sin(2 * np.pi * 360.0 * t_arr)).astype(np.float32)

    tel_bus = AcousticTelemetryBus()
    ov_det = PowersetOverlapDetector(num_threads=2)
    echo = ThreeClueEchoFusion()
    policy = MonotonicRiskPolicy()
    ledger = SpokenTextLedger()
    copilot = MeetingCopilotSidecar(topic="Soak Test")
    metrics = WaterfallMetrics()
    glossary = ["김태호", "을지로", "2차=second round", "Whitfield", "Brightline"]

    rng = np.random.default_rng(1)
    v_tts = rng.standard_normal(192).astype(np.float32)
    v_tts /= np.linalg.norm(v_tts)
    echo.mark_tts_spoken("Please sit over here", 0.0, "M1", v_tts)

    # Warmup
    ov_det.detect(chunk)
    rss_start = rss_mb()
    stage_ms: dict[str, list[float]] = {k: [] for k in ("telemetry", "overlap", "prosody", "glossary", "pipeline")}
    t_end = time.monotonic() + args.duration_sec
    iters = 0
    errors = 0

    while time.monotonic() < t_end:
        try:
            t0 = time.perf_counter()
            tel = tel_bus.observe(chunk, vad_active=True)
            ms_t = (time.perf_counter() - t0) * 1000.0
            stage_ms["telemetry"].append(ms_t)

            t0 = time.perf_counter()
            ov = ov_det.detect(chunk)
            ms_o = (time.perf_counter() - t0) * 1000.0
            stage_ms["overlap"].append(ms_o)
            metrics.observe_ms("vad", ms_t + ms_o)

            t0 = time.perf_counter()
            _ = detect_rising_intonation(chunk, text="괜찮아요.", lang="ko", snr_db=max(12.0, tel.snr_est_db))
            ms_p = (time.perf_counter() - t0) * 1000.0
            stage_ms["prosody"].append(ms_p)

            t0 = time.perf_counter()
            _ = select_glossary_terms("대신 이 차는 없습니다.", glossary, top_k=2)
            ms_g = (time.perf_counter() - t0) * 1000.0
            stage_ms["glossary"].append(ms_g)

            t0 = time.perf_counter()
            div = classify_divergence(["오늘", "회의"], ["오늘", "회의."])
            sig = signals_from_raw(min_margin=2.5, mean_logprob=-0.05, divergence=div.score, overlap_prob=ov.overlap_prob)
            _ = policy.decide(sig)
            _ = echo.evaluate(now_sec=iters * 0.5, tts_active=False, chunk_rms=0.05, asr_text="hello")
            ledger.record(iters * 0.5, "S1", "화요일", "Tuesday")
            copilot.record_turn(CopilotTurn(iters, "Speaker 1", "ko", "en", "안녕하세요.", "Hello.", iters * 0.5))
            ms_e = (time.perf_counter() - t0) * 1000.0
            stage_ms["pipeline"].append(ms_e)
            metrics.observe_ms("risk", ms_e)
            metrics.observe_ms("e2e", ms_t + ms_o + ms_p + ms_g + ms_e)
            iters += 1
        except Exception:
            errors += 1

    rss_end = rss_mb()
    prom = metrics.render_prometheus(room_stats={"active_rooms": 1, "active_participants": 2})
    assert "stity_stage_latency_ms_bucket" in prom and "stity_active_rooms 1" in prom

    summary = {
        "duration_sec": args.duration_sec,
        "iterations": iters,
        "errors": errors,
        "rss_start_mb": round(rss_start, 1),
        "rss_end_mb": round(rss_end, 1),
        "rss_growth_mb": round(rss_end - rss_start, 1),
        "stage_p50_p95_ms": {
            k: [round(float(np.percentile(v, 50)), 3), round(float(np.percentile(v, 95)), 3)]
            for k, v in stage_ms.items() if v
        },
        "prom_bytes": len(prom),
    }
    print(json.dumps(summary, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
