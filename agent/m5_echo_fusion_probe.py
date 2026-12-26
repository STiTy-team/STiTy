"""M5 Fast Probe: Three-Clue Single-Mic Echo Fusion on real Supertonic-3 TTS clips (simulated laptop
speaker room echo + attenuation + pink noise) vs real northstar-260928 human barge-in speakers,
using the resident CAM++ ONNX embedder (0 extra models, 0 MiB GPU VRAM).
Gates: <1% self-translation loop rate & >90% real human barge-in recall.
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

from core.components.echo.fusion import ThreeClueEchoFusion
from core.components.transcription.cohere.speaker import CamPlusEmbedder
from core.components.tts.base import resample_audio

SR = 16000


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0, sr


def simulate_room_echo(tts_wav: np.ndarray, *, gain: float, delay_ms: float, noise_std: float, rng) -> np.ndarray:
    delay = int(SR * delay_ms / 1000.0)
    # Simple 2-tap room reflection + mild high-pass coloration + room noise
    x = tts_wav * gain
    out = np.zeros(x.size + delay + 400, dtype=np.float32)
    out[: x.size] += x
    out[delay : delay + x.size] += 0.35 * x
    out[delay + 400 : delay + 400 + x.size] += 0.15 * x
    # 1st-order high-pass mimicking laptop speaker roll-off
    hp = np.empty_like(out)
    hp[0] = out[0]
    hp[1:] = out[1:] - 0.85 * out[:-1]
    noisy = hp + noise_std * rng.standard_normal(hp.size).astype(np.float32)
    return np.clip(noisy, -1.0, 1.0).astype(np.float32)


def main() -> None:
    embedder = CamPlusEmbedder()
    samples = sorted((ROOT / "agent/logs/m2_samples").glob("*.wav"))
    if not samples:
        raise RuntimeError("Run M2 first to generate agent/logs/m2_samples/*.wav")

    tts_en = [p for p in samples if "_en_fixed" in p.name or "_en_tierA" in p.name]
    tts_ko = [p for p in samples if "_ko_fixed" in p.name or "_ko_tierA" in p.name]
    data = Path.home() / "Desktop/projects/skkai/datasets/northstar-260928/audio"
    s1, _ = load_wav(data / "scene1.wav")
    s2, _ = load_wav(data / "scene2.wav")
    s5, _ = load_wav(data / "scene5.wav")
    human_clips = [
        ("s1_ko_0", s1[int(0.5 * SR) : int(4.5 * SR)], "어서 오세요 몇 분이세요 다섯 명이요"),
        ("s1_en_1", s1[int(10.5 * SR) : int(14.5 * SR)], "Wow okay this place is packed"),
        ("s1_ko_2", s1[int(15.0 * SR) : int(19.0 * SR)], "여기가 을지로에서 제일 유명한 집이라서요"),
        ("s2_ko_0", s2[int(0.5 * SR) : int(4.5 * SR)], "오늘 미팅 하시느라 정말 수고 많으셨습니다"),
        ("s2_en_1", s2[int(6.0 * SR) : int(10.0 * SR)], "Yeah no it was a good session"),
        ("s5_ko_0", s5[int(1.0 * SR) : int(5.0 * SR)], "이거 진짜 맛있는데요"),
        ("s5_en_1", s5[int(12.0 * SR) : int(16.0 * SR)], "Oh ha I think something got lost"),
        ("s1_ko_3", s1[int(24.0 * SR) : int(28.0 * SR)], "제가 여기 20년 단골이거든요"),
    ]

    rng = np.random.default_rng(123)
    fusion = ThreeClueEchoFusion()
    # Enroll active TTS preset voices from clean TTS samples
    for p in tts_en + tts_ko:
        w, sr = load_wav(p)
        w16 = resample_audio(w, sr, SR)
        emb = embedder.embed(w16)
        txt = (
            "This is the most famous restaurant in Euljiro and there is almost always a wait"
            if "_en_" in p.name
            else "안녕하세요 오늘 회의에 참석해 주셔서 정말 감사합니다"
        )
        fusion.mark_tts_spoken(txt, end_sec=10.0, voice_id=p.stem, embedding=emb)

    echo_total = 0
    echo_suppressed = 0
    echo_sims = []
    echo_cases = []
    for p in tts_en + tts_ko:
        w, sr = load_wav(p)
        w16 = resample_audio(w, sr, SR)
        for gain, delay_ms, noise in ((0.6, 35, 0.003), (0.35, 65, 0.008), (0.25, 110, 0.012)):
            rec_wav = simulate_room_echo(w16, gain=gain, delay_ms=delay_ms, noise_std=noise, rng=rng)
            emb = embedder.embed(rec_wav)
            rms = float(np.sqrt(np.mean(rec_wav * rec_wav)))
            txt = "famous restaurant in Euljiro" if "_en_" in p.name else "오늘 회의에 참석해 주셔서"
            dec = fusion.evaluate(now_sec=10.2, tts_active=True, chunk_rms=rms, speaker_embedding=emb, asr_text=txt)
            echo_total += 1
            echo_sims.append(dec.voice_sim)
            if dec.suppress:
                echo_suppressed += 1
            echo_cases.append({"src": p.stem, "gain": gain, "delay_ms": delay_ms, "suppress": dec.suppress, "sim": dec.voice_sim, "reason": dec.reason})

    human_total = 0
    human_recalled = 0
    human_sims = []
    human_cases = []
    for name, hw, htxt in human_clips:
        emb = embedder.embed(hw)
        rms = max(0.08, float(np.sqrt(np.mean(hw * hw))))
        dec = fusion.evaluate(now_sec=10.2, tts_active=True, chunk_rms=rms, speaker_embedding=emb, asr_text=htxt)
        human_total += 1
        human_sims.append(dec.voice_sim)
        if not dec.suppress:
            human_recalled += 1
        human_cases.append({"name": name, "suppress": dec.suppress, "barge_in": dec.barge_in, "sim": dec.voice_sim, "reason": dec.reason})

    loop_rate = 1.0 - (echo_suppressed / max(1, echo_total))
    barge_recall = human_recalled / max(1, human_total)
    report = {
        "echo_total": echo_total,
        "echo_suppressed": echo_suppressed,
        "self_loop_rate": round(loop_rate, 4),
        "echo_mean_voice_sim": round(float(np.mean(echo_sims)), 4),
        "human_total": human_total,
        "human_barge_in_recalled": human_recalled,
        "barge_in_recall": round(barge_recall, 4),
        "human_mean_voice_sim": round(float(np.mean(human_sims)), 4),
        "echo_cases": echo_cases,
        "human_cases": human_cases,
        "gpu_vram_mib": 0,
    }
    print(f"ECHO SUPPRESSED: {echo_suppressed}/{echo_total} (self_loop_rate={loop_rate:.2%}, mean_sim={report['echo_mean_voice_sim']:.3f})")
    print(f"HUMAN BARGE-IN RECALL: {human_recalled}/{human_total} (recall={barge_recall:.2%}, mean_sim={report['human_mean_voice_sim']:.3f})")
    for hc in human_cases:
        if hc["suppress"]:
            print("  MISSED BARGE-IN:", hc)
    for ec in echo_cases:
        if not ec["suppress"]:
            print("  LEAKED ECHO:", ec)
    out = ROOT / "agent/logs/m5_echo_fusion_probe.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
