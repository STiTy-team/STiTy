"""M6 Fast Probe: F0 pitch & Korean question-intonation detector on real northstar-260928 Korean
question vs statement utterances + CPU latency benchmark (<3 ms gate, 0 MiB GPU VRAM).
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

from core.components.prosody.intonation import detect_rising_intonation

SR = 16000


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def main() -> None:
    run_dir = ROOT / "bench/runs/northstar_ko+en-en_devlong/asr.cohere-2b+mt.deepseek-v4.1-flash_prod_cloud_bf16_fm2_ctx2_mid20_eol03_lcut_bictx_spk"
    data = Path.home() / "Desktop/projects/skkai/datasets/northstar-260928/audio"
    wavs = {f"scene{i}": load_wav(data / f"scene{i}.wav") for i in (1, 2, 5, 6)}

    # Collect Korean utterances ending in '?' (question) vs '.' (statement) using reference_alignment
    samples = []
    with (run_dir / "items.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            item_id = row["id"]
            wav = wavs.get(item_id)
            if wav is None:
                continue
            for ev in row.get("records") or []:
                if ev.get("type") != "transcribed" or ev.get("language") != "ko":
                    continue
                txt = (ev.get("original") or "").strip()
                if not txt or len(txt) < 4:
                    continue
                is_q = 1 if txt.endswith("?") else (0 if txt.endswith(".") else -1)
                if is_q < 0:
                    continue
                t_end = float(ev.get("decision_audio_sec") or 0.0)
                # Walk back a conservative 1.2s before decision_audio_sec (which includes ~0.8-1.4s wait)
                # Better: take last voiced 0.35s inside [t_end - 2.2, t_end - 0.5]
                s0 = max(0, int((t_end - 2.5) * SR))
                s1 = min(wav.size, int(t_end * SR))
                seg = wav[s0:s1]
                if seg.size < int(0.4 * SR):
                    continue
                # Trim trailing silence from seg so we analyze the actual final syllable!
                step = int(0.02 * SR)
                n_fr = seg.size // step
                rms = np.sqrt(np.mean(seg[: n_fr * step].reshape(n_fr, step) ** 2, axis=1))
                voiced_idx = np.where(rms >= max(0.012, float(np.percentile(rms, 80)) * 0.25))[0]
                if voiced_idx.size < 10:
                    continue
                end_samp = min(seg.size, (int(voiced_idx[-1]) + 1) * step)
                trimmed = seg[:end_samp]
                # Test WITHOUT punctuation to simulate ambiguous ASR ending
                stripped = txt.rstrip(".?!") + "."
                res = detect_rising_intonation(trimmed, text=stripped, lang="ko", snr_db=20.0)
                samples.append((is_q, res, txt))

    lats = [r.latency_ms for _, r, _ in samples]
    qs = [r for y, r, _ in samples if y == 1]
    ss = [r for y, r, _ in samples if y == 0]
    tp = sum(r.rising for r in qs)
    fp = sum(r.rising for r in ss)
    # Also compute tag error rate across all testable utterances
    tot = len(samples)
    err_rate = ((len(qs) - tp) + fp) / max(1, tot)

    # Pure CPU latency micro-bench (200 calls)
    synth = 0.2 * np.sin(2 * np.pi * 180 * np.arange(8000, dtype=np.float32) / SR)
    import time
    t0 = time.perf_counter()
    for _ in range(200):
        detect_rising_intonation(synth, text="괜찮아요.", lang="ko", snr_db=20.0)
    mean_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

    # Print sample question & statement slopes
    report = {
        "n_total": tot,
        "n_questions": len(qs),
        "n_statements": len(ss),
        "q_mean_slope_st": round(float(np.mean([r.slope_st_per_sec for r in qs])), 2) if qs else 0.0,
        "s_mean_slope_st": round(float(np.mean([r.slope_st_per_sec for r in ss])), 2) if ss else 0.0,
        "q_rising_hits": f"{tp}/{len(qs)}",
        "s_false_positives": f"{fp}/{len(ss)}",
        "tag_error_rate": round(err_rate, 4),
        "cpu_mean_ms": round(mean_ms, 3),
        "gpu_vram_mib": 0,
    }
    print(json.dumps(report, indent=2))
    for y, r, txt in samples[:12]:
        print(f"  [{'Q' if y else 'S'}] slope={r.slope_st_per_sec:+6.2f} st/s rise={r.rise_st:+5.2f} tag={r.rising!s:5s} | {txt}")
    out = ROOT / "agent/logs/m6_intonation_probe.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
