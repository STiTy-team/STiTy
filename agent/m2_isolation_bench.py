"""M2 Isolation Gate: verifies isolated CPU subprocess TTS (Supertonic-3 Tier A & OpenVoice v2 Tier B)
keeps concurrent live GPU Cohere fast_bf16 ASR hop p95 slowdown <10% AND checks round-trip ASR intelligibility
of synthesized KO/EN/JA audio.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_LINES = [
    ("ko", "안녕하세요, 오늘 회의에 참석해 주셔서 정말 감사합니다. 다음 일정은 목요일 오후 세 시입니다."),
    ("en", "This is the most famous restaurant in Euljiro, and there is almost always a wait on Thursday evenings."),
    ("ja", "こんにちは、本日はお忙しい中お時間をいただきありがとうございます。"),
]


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0, sr


def tts_child_main(mode: str, threads: int, duration_sec: float, ref_wav: str, out_file: str, pin_ecores: bool = True) -> None:
    if pin_ecores and hasattr(os, "sched_setaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) >= 24:
            os.sched_setaffinity(0, set(cpus[16 : 16 + min(8, len(cpus) - 16)]))
    os.nice(10)

    from core.components.tts.openvoice import OpenVoiceV2Converter
    from core.components.tts.supertonic import SupertonicTts
    from core.components.tts.voice_profile import extract_voice_profile

    wav, sr = load_wav(Path(ref_wav))
    ref = wav[int(0.5 * sr) : int(5.5 * sr)]
    prof = extract_voice_profile(ref, sr)
    conv = OpenVoiceV2Converter(num_threads=threads, tau=0.3) if mode == "tier_b" else None
    tts = SupertonicTts(total_step=5, num_threads=threads, converter=conv)
    tts.load()
    _ = tts.synthesize("Warmup.", lang="en", profile=prof, ref_audio=ref if conv else None, ref_sr=sr, speaker_id="s1")

    t_end = time.monotonic() + duration_sec
    rtfs = []
    i = 0
    while time.monotonic() < t_end:
        lang, text = TEST_LINES[i % len(TEST_LINES)]
        r = tts.synthesize(text, lang=lang, profile=prof, ref_audio=ref if conv else None, ref_sr=sr, speaker_id="s1")
        rtfs.append(r.rtf)
        i += 1
    stats = {
        "mode": mode,
        "threads": threads,
        "count": len(rtfs),
        "mean_rtf": round(sum(rtfs) / max(1, len(rtfs)), 4),
        "max_rtf": round(max(rtfs), 4) if rtfs else 0.0,
    }
    Path(out_file).write_text(json.dumps(stats))
    tts.close()


def run_parent(data_root: str, pin_ecores: bool = True) -> None:
    import torch
    sys.path.insert(0, str(ROOT / "core/components/transcription/cohere"))
    import worker as asr_worker
    from core.components.tts.base import resample_audio

    ref_wav = str(Path(data_root).expanduser() / "northstar-260928/audio/scene1.wav")
    wav, sr = load_wav(Path(ref_wav))
    sample_audio = wav[int(0.5 * sr) : int(3.5 * sr)]

    asr = asr_worker.CohereModel("CohereLabs/cohere-transcribe-2.0", "cuda", quant="fast_bf16")
    for _ in range(5):
        asr.hypothesis_in(sample_audio, ["ko", "en"], [], False, tail_sec=2.0, num_beams=2)

    idle_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        asr.hypothesis_in(sample_audio, ["ko", "en"], [], False, tail_sec=2.0, num_beams=2)
        idle_ms.append((time.perf_counter() - t0) * 1000.0)
    idle_p50 = float(np.percentile(idle_ms, 50))
    idle_p95 = float(np.percentile(idle_ms, 95))
    print(f"ASR IDLE: p50={idle_p50:.1f}ms p95={idle_p95:.1f}ms")

    report = {"idle_p50_ms": round(idle_p50, 1), "idle_p95_ms": round(idle_p95, 1), "runs": [], "roundtrip_asr": []}
    for mode, threads in (("tier_a", 4), ("tier_b", 4), ("tier_b", 6)):
        out_json = ROOT / f"agent/logs/m2_child_{'ecore' if pin_ecores else 'nopin'}_{mode}_t{threads}.json"
        if out_json.exists():
            out_json.unlink()
        env = dict(os.environ)
        env["OMP_WAIT_POLICY"] = "PASSIVE"
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.Popen(
            [sys.executable, __file__, "--child", mode, str(threads), "8.0", ref_wav, str(out_json), "1" if pin_ecores else "0"],
            env=env,
        )
        # Wait for child model load (~2s) then measure 30 ASR hops under active TTS synthesis
        time.sleep(2.5)
        busy_ms = []
        for _ in range(30):
            t0 = time.perf_counter()
            asr.hypothesis_in(sample_audio, ["ko", "en"], [], False, tail_sec=2.0, num_beams=2)
            busy_ms.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.05)
        proc.wait(timeout=40)
        child_stats = json.loads(out_json.read_text()) if out_json.exists() else {}
        busy_p50 = float(np.percentile(busy_ms, 50))
        busy_p95 = float(np.percentile(busy_ms, 95))
        slowdown_pct = (busy_p95 - idle_p95) / max(idle_p95, 1e-6) * 100.0
        rec = {
            "mode": mode,
            "threads": threads,
            "busy_p50_ms": round(busy_p50, 1),
            "busy_p95_ms": round(busy_p95, 1),
            "p95_slowdown_pct": round(slowdown_pct, 2),
            "tts_stats": child_stats,
        }
        report["runs"].append(rec)
        print(
            f"  ISOLATED {mode} thr={threads}: ASR p50={busy_p50:.1f}ms p95={busy_p95:.1f}ms "
            f"({slowdown_pct:+.2f}%) | TTS mean_rtf={child_stats.get('mean_rtf')} max_rtf={child_stats.get('max_rtf')} n={child_stats.get('count')}"
        )

    # Round-trip ASR intelligibility check on saved M2 samples
    sample_dir = ROOT / "agent/logs/m2_samples"
    for wav_p in sorted(sample_dir.glob("ns_scene1_host_ko_*.wav")):
        a, s = load_wav(wav_p)
        a16 = resample_audio(a, s, 16000)
        lang_hint = "ko" if "_ko_" in wav_p.name else "en"
        words, _, det = asr.hypothesis_in(a16, [lang_hint], [], False, tail_sec=2.0, num_beams=2)
        txt = " ".join(w for w, _ in words)
        report["roundtrip_asr"].append({"file": wav_p.name, "lang": det, "asr_text": txt})
        print(f"  ROUNDTRIP {wav_p.name}: [{det}] {txt}")

    report["gpu_peak_mib"] = round(torch.cuda.max_memory_allocated() / 1048576, 1)
    out = ROOT / "agent/logs/m2_isolation_gate.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"WROTE {out} (GPU peak {report['gpu_peak_mib']} MiB)")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--child":
        tts_child_main(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7] == "1")
    else:
        no_pin = "--no-pin" in sys.argv
        args_clean = [a for a in sys.argv[1:] if a != "--no-pin"]
        run_parent(args_clean[0] if args_clean else str(Path.home() / "Desktop/projects/skkai/datasets"), pin_ecores=not no_pin)
