"""M2 Fast Probe: CPU Supertonic-3 ONNX + acoustic speaker voice matching + OpenVoice v2 ONNX cloning.

Benchmarks:
  1. Supertonic-3 CPU RTF & latency across ko/en/ja (steps 5 & 8, threads 2/4/8).
  2. Tier A acoustic profile matching & continuous style interpolation (M1-M5 / F1-F5).
  3. Tier B OpenVoice v2 ONNX zero-shot tone-color conversion (tau=0.3) end-to-end RTF.
  4. CAM++ speaker cosine similarity (if real speaker clips are readable; else synthetic pitch/formant clips).
  5. Optional concurrent live GPU ASR load test (--with-gpu-asr): measures Cohere 2B fast_bf16 hop p50/p95
     idle vs continuous CPU TTS load (gate: <10% hop p95 impact, RTF < 0.30).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.components.transcription.cohere.speaker import CamPlusEmbedder
from core.components.tts.base import resample_audio
from core.components.tts.openvoice import OpenVoiceV2Converter
from core.components.tts.supertonic import SupertonicTts
from core.components.tts.voice_profile import extract_voice_profile

TEST_LINES = [
    ("ko", "안녕하세요, 오늘 회의에 참석해 주셔서 정말 감사합니다. 다음 일정은 목요일 오후 세 시입니다."),
    ("en", "This is the most famous restaurant in Euljiro, and there is almost always a wait on Thursday evenings."),
    ("ja", "こんにちは、本日はお忙しい中お時間をいただきありがとうございます。"),
]


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio, -1.0, 1.0)
    int16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(int16.tobytes())


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0, sr


def cosine(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(np.dot(a, b)), 4)


def make_synthetic_speaker_clip(f0_hz: float, dur_sec: float = 4.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sr * dur_sec), dtype=np.float32) / sr
    wave_sig = np.zeros_like(t)
    for h in range(1, 10):
        amp = 1.0 / (h ** 1.15)
        wave_sig += amp * np.sin(2.0 * np.pi * f0_hz * h * t)
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.2 * t)
    sig = 0.18 * (wave_sig / np.max(np.abs(wave_sig))) * env
    return sig.astype(np.float32)


def get_reference_clips(data_root: Path) -> list[tuple[str, np.ndarray, int]]:
    s1 = data_root / "northstar-260928/audio/scene1.wav"
    s2 = data_root / "northstar-260928/audio/scene2.wav"
    clips = []
    if s1.is_file():
        wav, sr = load_wav(s1)
        clips.append(("ns_scene1_host_ko", wav[int(0.5 * sr) : int(5.5 * sr)], sr))
        clips.append(("ns_scene1_guest_en", wav[int(10.5 * sr) : int(15.0 * sr)], sr))
    if s2.is_file():
        wav, sr = load_wav(s2)
        clips.append(("ns_scene2_spk1", wav[int(1.0 * sr) : int(6.0 * sr)], sr))
    if not clips:
        clips.append(("synth_male_115hz", make_synthetic_speaker_clip(115.0), 16000))
        clips.append(("synth_female_215hz", make_synthetic_speaker_clip(215.0), 16000))
    return clips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(Path.home() / "Desktop/projects/skkai/datasets"))
    ap.add_argument("--out-dir", default="agent/logs/m2_samples")
    ap.add_argument("--out-json", default="agent/logs/m2_tts_probe.json")
    ap.add_argument("--with-gpu-asr", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-sweep", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    clips = get_reference_clips(Path(args.data_root).expanduser())
    embedder = CamPlusEmbedder()
    results: dict = {"clips": [], "supertonic_sweep": [], "tier_ab_similarity": [], "concurrent_load": None}

    print(f"=== M2 REFERENCE CLIPS ({len(clips)}) ===")
    clip_data = []
    for name, wav, sr in clips:
        prof = extract_voice_profile(wav, sr)
        emb = embedder.embed(resample_audio(wav, sr, 16000))
        clip_data.append((name, wav, sr, prof, emb))
        results["clips"].append({"name": name, "profile": prof.__dict__})
        print(f"  {name}: f0={prof.f0_median_hz}Hz spread={prof.f0_spread_hz} cent={prof.spectral_centroid_hz}Hz rate={prof.speech_rate_sps}sps gender={prof.gender_score:+.2f} age={prof.age_proxy:.2f}")

    if not args.skip_sweep:
        print("\n=== SUPERTONIC-3 CPU SWEEP (steps x threads) ===")
        for steps in (5, 8):
            for n_thr in (2, 4, 8):
                tts = SupertonicTts(total_step=steps, num_threads=n_thr)
                tts.load()
                _ = tts.synthesize("Warmup test.", lang="en", override_voice="M1")
                rtfs = []
                mss = []
                for lang, line in TEST_LINES:
                    res = tts.synthesize(line, lang=lang, override_voice="M1")
                    rtfs.append(res.rtf)
                    mss.append(res.synth_ms)
                rec = {
                    "steps": steps,
                    "threads": n_thr,
                    "mean_rtf": round(sum(rtfs) / len(rtfs), 4),
                    "max_rtf": round(max(rtfs), 4),
                    "mean_ms": round(sum(mss) / len(mss), 1),
                    "per_lang_rtf": {l: r for (l, _), r in zip(TEST_LINES, rtfs)},
                }
                results["supertonic_sweep"].append(rec)
                print(f"  steps={steps} thr={n_thr}: mean_rtf={rec['mean_rtf']:.4f} max_rtf={rec['max_rtf']:.4f} mean_ms={rec['mean_ms']:.1f} {rec['per_lang_rtf']}")
                tts.close()

    print("\n=== TIER A (STYLE INTERPOLATION) vs TIER B (OPENVOICE-V2 ONNX CLONING) ===")
    conv = OpenVoiceV2Converter(num_threads=args.threads, tau=0.3)
    tts_base = SupertonicTts(total_step=5, num_threads=args.threads, converter=None)
    tts_clone = SupertonicTts(total_step=5, num_threads=args.threads, converter=conv)
    tts_base.load()
    tts_clone.load()
    _ = tts_base.synthesize("Warmup.", lang="en", override_voice="M1")
    for name, wav, sr, prof, ref_emb in clip_data:
        for lang, text in TEST_LINES[:2]:
            r_fixed = tts_base.synthesize(text, lang=lang, override_voice="M1")
            r_tier_a = tts_base.synthesize(text, lang=lang, profile=prof)
            r_tier_b = tts_clone.synthesize(
                text, lang=lang, profile=prof, ref_audio=wav, ref_sr=sr, speaker_id=name
            )
            # Warmed cloning timing (speaker tone already cached in memory!)
            r_tier_b_warm = tts_clone.synthesize(
                text, lang=lang, profile=prof, ref_audio=wav, ref_sr=sr, speaker_id=name
            )
            sim_fixed = cosine(ref_emb, embedder.embed(resample_audio(r_fixed.audio, r_fixed.sample_rate, 16000)))
            sim_a = cosine(ref_emb, embedder.embed(resample_audio(r_tier_a.audio, r_tier_a.sample_rate, 16000)))
            sim_b = cosine(ref_emb, embedder.embed(resample_audio(r_tier_b_warm.audio, r_tier_b_warm.sample_rate, 16000)))
            rec = {
                "clip": name,
                "lang": lang,
                "tier_a_voice": r_tier_a.voice_id,
                "tier_a_rtf": r_tier_a.rtf,
                "tier_a_ms": r_tier_a.synth_ms,
                "tier_b_cold_rtf": r_tier_b.rtf,
                "tier_b_warm_rtf": r_tier_b_warm.rtf,
                "tier_b_warm_ms": r_tier_b_warm.synth_ms,
                "campp_sim_fixed_M1": sim_fixed,
                "campp_sim_tier_a": sim_a,
                "campp_sim_tier_b_openvoice": sim_b,
            }
            results["tier_ab_similarity"].append(rec)
            print(
                f"  [{name} -> {lang}] A({r_tier_a.voice_id}): rtf={r_tier_a.rtf:.3f} sim={sim_a} | "
                f"B(OpenVoice warm): rtf={r_tier_b_warm.rtf:.3f} ({r_tier_b_warm.synth_ms:.0f}ms) sim={sim_b} | fixed_M1 sim={sim_fixed}"
            )
            if name == clip_data[0][0]:
                save_wav(out_dir / f"{name}_{lang}_fixed.wav", r_fixed.audio, r_fixed.sample_rate)
                save_wav(out_dir / f"{name}_{lang}_tierA.wav", r_tier_a.audio, r_tier_a.sample_rate)
                save_wav(out_dir / f"{name}_{lang}_tierB_clone.wav", r_tier_b_warm.audio, r_tier_b_warm.sample_rate)

    if args.with_gpu_asr:
        print("\n=== CONCURRENT LIVE GPU ASR LOAD GATE ===")
        import torch
        sys.path.insert(0, str(ROOT / "core/components/transcription/cohere"))
        import worker as asr_worker

        asr = asr_worker.CohereModel("CohereLabs/cohere-transcribe-2.0", "cuda", quant="fast_bf16")
        sample_audio = clips[0][1]
        if sample_audio.size < 16000 * 3:
            sample_audio = np.tile(sample_audio, 2)[: 16000 * 3]
        else:
            sample_audio = sample_audio[: 16000 * 3]
        # Warmup GPU
        for _ in range(3):
            asr.hypothesis_in(sample_audio, ["ko", "en"], [], False, tail_sec=2.0, num_beams=2)
        idle_ms = []
        for _ in range(25):
            t0 = time.perf_counter()
            asr.hypothesis_in(sample_audio, ["ko", "en"], [], False, tail_sec=2.0, num_beams=2)
            idle_ms.append((time.perf_counter() - t0) * 1000.0)

        stop_evt = threading.Event()
        tts_runs = [0]
        tts_rtfs = []

        def cpu_tts_loop():
            i = 0
            while not stop_evt.is_set():
                lang, txt = TEST_LINES[i % len(TEST_LINES)]
                r = tts_clone.synthesize(
                    txt, lang=lang, profile=clip_data[0][3],
                    ref_audio=clip_data[0][1], ref_sr=clip_data[0][2], speaker_id=clip_data[0][0],
                )
                tts_runs[0] += 1
                tts_rtfs.append(r.rtf)
                i += 1

        th = threading.Thread(target=cpu_tts_loop, daemon=True)
        th.start()
        time.sleep(0.3)
        busy_ms = []
        for _ in range(25):
            t0 = time.perf_counter()
            asr.hypothesis_in(sample_audio, ["ko", "en"], [], False, tail_sec=2.0, num_beams=2)
            busy_ms.append((time.perf_counter() - t0) * 1000.0)
        stop_evt.set()
        th.join(timeout=10)

        idle_p50 = float(np.percentile(idle_ms, 50))
        idle_p95 = float(np.percentile(idle_ms, 95))
        busy_p50 = float(np.percentile(busy_ms, 50))
        busy_p95 = float(np.percentile(busy_ms, 95))
        p95_impact = (busy_p95 - idle_p95) / max(idle_p95, 1e-6)
        peak_mib = torch.cuda.max_memory_allocated() / 1048576
        results["concurrent_load"] = {
            "asr_idle_p50_ms": round(idle_p50, 1),
            "asr_idle_p95_ms": round(idle_p95, 1),
            "asr_busy_p50_ms": round(busy_p50, 1),
            "asr_busy_p95_ms": round(busy_p95, 1),
            "p95_slowdown_pct": round(p95_impact * 100.0, 2),
            "tts_completed_during_asr": tts_runs[0],
            "tts_mean_rtf_under_load": round(sum(tts_rtfs) / max(1, len(tts_rtfs)), 4),
            "gpu_peak_mib": round(peak_mib, 1),
        }
        print(f"  ASR idle p50={idle_p50:.1f}ms p95={idle_p95:.1f}ms | busy p50={busy_p50:.1f}ms p95={busy_p95:.1f}ms | slowdown={p95_impact*100:+.2f}% | TTS under load rtf={results['concurrent_load']['tts_mean_rtf_under_load']:.4f} | GPU peak={peak_mib:.0f}MiB")

    tts_base.close()
    tts_clone.close()
    conv.close()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nWROTE {args.out_json}")


if __name__ == "__main__":
    main()
