"""Unified multi-signal trace dumper & beam-divergence diagnostic (M1, dev/diagnostic splits only).

Modes:
  1. Analyze existing JSONL traces on CPU ($0, zero GPU/dataset access):
       python3 -I agent/dump_risk_traces.py --analyze-only agent/logs/trace_ns_bf16.jsonl agent/logs/trace_v3_fp16.jsonl
  2. Dump fresh multi-signal per-hop traces (beam1, beam2, margins, AlignAtt, acoustic telemetry,
     optional CPU CAM++ speaker similarity & label, beam divergence):
       core/components/transcription/cohere/.venv/bin/python -u agent/dump_risk_traces.py \
         --split ns_devlong --mode bf16 --speaker --out agent/logs/risk_trace_ns_bf16.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "agent"))

from beam_divergence import classify_beam_divergence, summarize_divergence_records

SR = 16000
OPEN_LANGS = sorted({"ar", "de", "el", "en", "es", "fr", "it", "ko", "nl", "pl", "pt", "vi", "ja", "zh"})
ALLOWED_SPLITS = {
    "ns_devlong": "northstar-260928",
    "v3_devlong": "northstar-v3",
    "chaos_devlong": "northstar-chaos",
    "hike_devlong": "hike-longform",
}


def compute_acoustic_telemetry(audio: np.ndarray, *, sr: int = SR, frame_ms: int = 20) -> dict:
    if audio.size == 0:
        return {
            "rms_db": -96.0,
            "voiced_rms_db": -96.0,
            "noise_floor_db": -96.0,
            "snr_est_db": 0.0,
            "clip_frac": 0.0,
            "zcr": 0.0,
            "speech_frac": 0.0,
        }
    x = np.asarray(audio, dtype=np.float32)
    x = np.where(np.isfinite(x), x, 0.0)
    rms_all = float(np.sqrt(np.mean(x * x)))
    rms_db = 20.0 * math.log10(max(rms_all, 1e-5))
    clip_frac = float(np.mean(np.abs(x) >= 0.99))
    zcr = float(np.mean(np.signbit(x[1:]) != np.signbit(x[:-1]))) if x.size > 1 else 0.0

    step = max(1, int(sr * frame_ms / 1000))
    n_frames = x.size // step
    if n_frames == 0:
        return {
            "rms_db": round(rms_db, 2),
            "voiced_rms_db": round(rms_db, 2),
            "noise_floor_db": round(rms_db, 2),
            "snr_est_db": 0.0,
            "clip_frac": round(clip_frac, 5),
            "zcr": round(zcr, 4),
            "speech_frac": 1.0 if rms_all >= 0.01 else 0.0,
        }

    frames = x[: n_frames * step].reshape(n_frames, step)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-5))
    noise_floor_db = float(np.percentile(frame_db, 15))
    speech_p90_db = float(np.percentile(frame_db, 90))
    voiced_mask = frame_rms >= max(0.008, float(np.percentile(frame_rms, 20)) * 2.0)
    voiced_rms_db = float(np.mean(frame_db[voiced_mask])) if voiced_mask.any() else noise_floor_db
    snr_est_db = max(0.0, speech_p90_db - noise_floor_db)
    return {
        "rms_db": round(rms_db, 2),
        "voiced_rms_db": round(voiced_rms_db, 2),
        "noise_floor_db": round(noise_floor_db, 2),
        "snr_est_db": round(snr_est_db, 2),
        "clip_frac": round(clip_frac, 5),
        "zcr": round(zcr, 4),
        "speech_frac": round(float(np.mean(voiced_mask)), 3),
    }


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def analyze_trace_files(paths: list[str], out_json: str | None = None) -> dict:
    report = {}
    for p in paths:
        path = Path(p)
        records = []
        with path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        summary = summarize_divergence_records(records)
        margin_by_kind = {}
        from collections import defaultdict
        buckets = defaultdict(list)
        for rec in records:
            if rec.get("loop_restart"):
                continue
            b1 = rec.get("beam1") or []
            b2 = rec.get("beam2") or []
            if not b1 or not b2:
                continue
            div = rec.get("divergence") or classify_beam_divergence(
                [w["t"] if isinstance(w, dict) else w for w in b1],
                b2,
                rec.get("beam_diff"),
            )
            min_ms = [w["min_m"] for w in b1 if isinstance(w, dict) and "min_m" in w]
            if min_ms:
                buckets[div["kind"]].append(min(min_ms))
        for k, vals in buckets.items():
            margin_by_kind[k] = round(sum(vals) / len(vals), 3)
        summary["mean_min_token_margin_by_kind"] = margin_by_kind
        report[path.name] = summary

        print(f"=== {path.name} ({summary['steps']} steps) ===")
        print(f"  tiers: {summary['counts_by_tier']}  low_risk_share={summary['low_risk_share']:.1%}  mean_div={summary['mean_divergence_score']:.3f}")
        print(f"  kinds: {summary['counts_by_kind']}")
        print(f"  mean_min_margin_by_kind: {margin_by_kind}")
        for ex in summary["high_risk_examples"][:5]:
            print(f"    [{ex['scene']} t={ex['t_scene']}s] {ex['kind']} score={ex['score']:.2f} diff={ex['beam_diff']} {ex['changed']}")

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"WROTE {out_json}")
    return report


def run_trace_dump(args) -> None:
    import torch

    if "testlong" in args.split or "test" in args.split:
        raise ValueError(f"Refusing to dump text traces on held-out split: {args.split}")
    if args.split not in ALLOWED_SPLITS:
        raise ValueError(f"Unsupported split {args.split}; allowed: {sorted(ALLOWED_SPLITS)}")

    sys.path.insert(0, str(ROOT / "core/components/transcription/cohere"))
    import worker
    import speaker as speaker_mod
    import dump_trace

    data_root = Path(args.data_root).expanduser()
    folder = ALLOWED_SPLITS[args.split]
    cuts_all = json.loads((ROOT / "agent/logs/dev_vad_cuts.json").read_text())
    if args.split not in cuts_all:
        raise KeyError(f"{args.split} missing from agent/logs/dev_vad_cuts.json")
    cuts = cuts_all[args.split]
    if args.scenes:
        wanted = {s.strip() for s in args.scenes.split(",") if s.strip()}
        cuts = {k: v for k, v in cuts.items() if k in wanted}

    model = dump_trace.TracingCohereModel("CohereLabs/cohere-transcribe-2.0", args.mode)
    tracker = None
    if args.speaker:
        embedder = speaker_mod.CamPlusEmbedder()
        tracker = speaker_mod.OnlineSpeakerTracker(embedder, threshold=0.38)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    transcripts = {}
    t_wall0 = time.perf_counter()
    total_audio_s = 0.0
    all_records = []

    class MultiSignalStream(dump_trace.TracingStream):
        def _step(self, t: int, last: bool) -> None:
            before_len = len(self.trace_sink)
            super()._step(t, last)
            if len(self.trace_sink) == before_len:
                return
            rec = self.trace_sink[-1]
            if rec.get("loop_restart"):
                return
            window = self._window(t)
            rec["acoustic"] = compute_acoustic_telemetry(window)
            b1_words = [w["t"] for w in rec.get("beam1") or []]
            b2_words = rec.get("beam2") or []
            rec["divergence"] = classify_beam_divergence(b1_words, b2_words, rec.get("beam_diff"))
            for w in rec.get("beam1") or []:
                w["edge_dist"] = round(rec["window_s"] - w["e"], 3) if w.get("e") is not None else None
            if tracker is not None:
                t_s0 = time.perf_counter()
                tail_audio = window[-min(len(window), 3 * SR) :]
                vec = tracker.embed_audio(tail_audio)
                spk_label = ""
                spk_sim = None
                if vec is not None:
                    best_entry, best_sim = tracker._best_match(vec)
                    spk_sim = round(float(best_sim), 4) if best_entry is not None else None
                    spk_label = tracker.assign_vector(vec, lang=rec.get("lang", ""), lang_margin=0.0, learn=last)
                rec["speaker"] = {
                    "label": spk_label,
                    "sim": spk_sim,
                    "ms": round((time.perf_counter() - t_s0) * 1000, 1),
                }

    with out_path.open("w") as f:
        for scene, info in cuts.items():
            wav_path = data_root / folder / "audio" / f"{scene}.wav"
            wav = load_wav(wav_path)
            total_audio_s += len(wav) / SR
            flushes = info["flushes"]
            bounds = [0.0, *flushes, len(wav) / SR]
            if tracker is not None:
                tracker.reset()
            scene_texts = []
            for utt_idx, (s0, s1) in enumerate(zip(bounds, bounds[1:])):
                seg = wav[int(s0 * SR) : int(s1 * SR)]
                if len(seg) < int(0.1 * SR):
                    continue
                sink = []
                stream = MultiSignalStream(
                    model, None, hop=args.hop, poll=0.1, window=20.0, keep=6.0,
                    agreement=args.agreement, endpoint_silence=0.0, languages=OPEN_LANGS,
                    language_tail=3.0, num_beams=args.beams, escape_loops=True,
                    recover_gap=1.5, trace_sink=sink, scene=scene, utt_idx=utt_idx, utt_start_sec=s0,
                )
                step_samples = int(0.1 * SR)
                for pos in range(0, len(seg), step_samples):
                    stream.feed(seg[pos : pos + step_samples])
                stream.close()
                ft = stream.final_text().strip()
                if ft:
                    scene_texts.append(ft)
                for rec in sink:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    all_records.append(rec)
            transcripts[scene] = " ".join(scene_texts)
            print(f"[{args.split}/{args.mode}] {scene}: {len(scene_texts)} utts", flush=True)

    wall = time.perf_counter() - t_wall0
    peak_mb = torch.cuda.max_memory_allocated() / 1048576
    div_summary = summarize_divergence_records(all_records)
    summary = {
        "split": args.split,
        "mode": args.mode,
        "beams": args.beams,
        "hop": args.hop,
        "agreement": args.agreement,
        "speaker_enabled": bool(args.speaker),
        "wall_sec": round(wall, 1),
        "audio_sec": round(total_audio_s, 1),
        "rtf": round(wall / max(1e-6, total_audio_s), 3),
        "steps": len(all_records),
        "peak_mb": round(peak_mb, 1),
        "divergence": div_summary,
        "transcripts": transcripts,
    }
    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"DONE wall={wall:.1f}s rtf={summary['rtf']} peak={peak_mb:.0f}MB -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze-only", nargs="+", help="Analyze existing trace JSONL files without GPU/datasets")
    ap.add_argument("--out-json", help="Optional JSON output path for --analyze-only")
    ap.add_argument("--split", choices=sorted(ALLOWED_SPLITS))
    ap.add_argument("--mode", choices=["fp16", "bf16", "4bit"], default="bf16")
    ap.add_argument("--beams", type=int, default=2)
    ap.add_argument("--hop", type=float, default=0.5)
    ap.add_argument("--agreement", type=int, default=3)
    ap.add_argument("--speaker", action="store_true", help="Attach CPU CAM++ speaker label & similarity")
    ap.add_argument("--scenes", default="", help="Optional comma-separated scene subset")
    ap.add_argument("--data-root", default=str(Path.home() / "Desktop/projects/skkai/datasets"))
    ap.add_argument("--out", default="agent/logs/risk_trace.jsonl")
    args = ap.parse_args()

    if args.analyze_only:
        analyze_trace_files(args.analyze_only, args.out_json)
        return
    if not args.split:
        ap.error("Either --analyze-only or --split is required")
    run_trace_dump(args)


if __name__ == "__main__":
    main()
