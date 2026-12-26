"""M3 Fast Probe: evaluate parallel AcousticTelemetryBus stats & VAD-gated ultra-quiet leveling
on real northstar-260928 clean audio, simulated ultra-quiet (-18 dB & -24 dB) speech, and noisy speech
using Cohere 2B fast_bf16 (0 API cost).
"""

from __future__ import annotations

import json
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core/components/transcription/cohere"))

from core.components.telemetry.acoustic import AcousticTelemetryBus, vad_gated_quiet_level
import worker as asr_worker

SR = 16000
NON_WORD = re.compile(r"[^\w\s]")


def norm_chars(s: str) -> str:
    return "".join(NON_WORD.sub("", s.lower()).split())


def cer(ref: str, hyp: str) -> float:
    a, b = list(norm_chars(ref)), list(norm_chars(hyp))
    if not a:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1] / len(a)


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def main() -> None:
    data_root = Path.home() / "Desktop/projects/skkai/datasets"
    s1 = load_wav(data_root / "northstar-260928/audio/scene1.wav")
    s2 = load_wav(data_root / "northstar-260928/audio/scene2.wav")

    # Pick 6 real utterances (KO & EN) ~4-6s each
    clips = [
        ("s1_ko_1", s1[0 : int(5.5 * SR)], "ko"),
        ("s1_en_1", s1[int(10.5 * SR) : int(14.5 * SR)], "en"),
        ("s1_ko_2", s1[int(14.5 * SR) : int(20.0 * SR)], "ko"),
        ("s2_ko_1", s2[0 : int(5.5 * SR)], "ko"),
        ("s2_en_1", s2[int(5.5 * SR) : int(11.5 * SR)], "en"),
        ("s2_ko_2", s2[int(12.0 * SR) : int(18.0 * SR)], "ko"),
    ]

    asr = asr_worker.CohereModel("CohereLabs/cohere-transcribe-2.0", "cuda", quant="fast_bf16")
    # Use clean raw decode as reference transcript to isolate level/noise degradation!
    refs = {}
    for cid, wav, lang in clips:
        words, _, _ = asr.hypothesis_in(wav, [lang], [], False, tail_sec=2.0, num_beams=2)
        refs[cid] = " ".join(w for w, _ in words)

    rng = np.random.default_rng(42)
    conditions = [
        ("clean", lambda w: w),
        ("quiet_m18db", lambda w: w * (10.0 ** (-18.0 / 20.0))),
        ("quiet_m24db", lambda w: w * (10.0 ** (-24.0 / 20.0))),
        ("quiet_m24db_plus_noise", lambda w: np.clip(w * (10.0 ** (-24.0 / 20.0)) + 0.002 * rng.standard_normal(w.size).astype(np.float32), -1.0, 1.0)),
    ]

    report = {"cpu_ms_per_chunk": None, "conditions": {}}
    lat_bus = AcousticTelemetryBus()
    t0 = time.perf_counter()
    for _ in range(200):
        lat_bus.observe(clips[0][1][:3200], vad_active=True)
    report["cpu_ms_per_chunk"] = round((time.perf_counter() - t0) * 1000.0 / 200.0, 3)

    for cond_name, fn in conditions:
        raw_cers = []
        lvl_cers = []
        quiet_alerts = 0
        mean_vdb = []
        for cid, wav, lang in clips:
            x = fn(wav)
            bus = AcousticTelemetryBus(persist_chunks=1)
            tel = bus.observe(x, vad_active=True)
            mean_vdb.append(tel.voiced_rms_db)
            if tel.quiet_alert:
                quiet_alerts += 1
            x_lvl = vad_gated_quiet_level(x, vad_active=True, voiced_rms_db=tel.voiced_rms_db)
            w_raw, _, _ = asr.hypothesis_in(x, [lang], [], False, tail_sec=2.0, num_beams=2)
            w_lvl, _, _ = asr.hypothesis_in(x_lvl, [lang], [], False, tail_sec=2.0, num_beams=2)
            h_raw = " ".join(w for w, _ in w_raw)
            h_lvl = " ".join(w for w, _ in w_lvl)
            raw_cers.append(cer(refs[cid], h_raw))
            lvl_cers.append(cer(refs[cid], h_lvl))
        rec = {
            "mean_voiced_dbfs": round(sum(mean_vdb) / len(mean_vdb), 2),
            "quiet_alert_hits": f"{quiet_alerts}/{len(clips)}",
            "raw_cer": round(sum(raw_cers) / len(raw_cers), 4),
            "leveled_cer": round(sum(lvl_cers) / len(lvl_cers), 4),
            "delta_cer": round((sum(lvl_cers) - sum(raw_cers)) / len(raw_cers), 4),
        }
        report["conditions"][cond_name] = rec
        print(f"  {cond_name:24s} voiced={rec['mean_voiced_dbfs']:6.1f}dBFS alerts={rec['quiet_alert_hits']} | raw_CER={rec['raw_cer']:.4f} vs leveled_CER={rec['leveled_cer']:.4f} ({rec['delta_cer']:+.4f})")

    # Also test real quiet speaker clips from northstar-chaos if available!
    chaos_dir = data_root / "northstar-chaos/audio"
    if chaos_dir.is_dir():
        c_wavs = sorted(chaos_dir.glob("*quiet*.wav"))[:3]
        if c_wavs:
            print(f"Found {len(c_wavs)} chaos quiet wavs (checking telemetry)")
            for cp in c_wavs:
                cw = load_wav(cp)
                cbus = AcousticTelemetryBus(persist_chunks=2)
                tel = cbus.observe(cw[: min(cw.size, 6 * SR)], vad_active=True)
                print(f"  chaos {cp.name}: voiced={tel.voiced_rms_db}dBFS snr={tel.snr_est_db}dB hint={tel.coach_hint}")

    out = ROOT / "agent/logs/m3_quiet_leveling_probe.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Telemetry CPU cost: {report['cpu_ms_per_chunk']} ms / 200ms chunk | WROTE {out}")


if __name__ == "__main__":
    main()
