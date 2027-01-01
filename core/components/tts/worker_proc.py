import argparse
import base64
import json
import os
import sys
from pathlib import Path

import numpy as np

from .base import resample_audio, trim_silence
from .openvoice import OpenVoiceV2Converter
from .supertonic import SupertonicTts
from .voice_profile import EphemeralVoiceBuffer, extract_voice_profile


MAX_SPEAKERS = 32
MIN_VOICED_SEC = 0.4


def _pin_background_cores(max_cores: int = 8) -> None:
    if hasattr(os, "sched_setaffinity"):
        try:
            cpus = sorted(os.sched_getaffinity(0))
            if len(cpus) >= 24:
                os.sched_setaffinity(0, set(cpus[16 : 16 + min(max_cores, len(cpus) - 16)]))
        except OSError:
            pass
    try:
        os.nice(10)
    except OSError:
        pass


def _decode_pcm16_b64(payload: str) -> np.ndarray:
    raw = base64.b64decode(payload)
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _encode_pcm16_b64(audio: np.ndarray) -> str:
    clipped = np.clip(audio, -1.0, 1.0)
    return base64.b64encode((clipped * 32767.0).astype(np.int16).tobytes()).decode("ascii")


def serve_stdio(*, mode: str, num_threads: int, total_step: int, tau: float, pin_ecores: bool) -> None:
    if pin_ecores:
        _pin_background_cores()
    else:
        try:
            os.nice(10)
        except OSError:
            pass
    conv = OpenVoiceV2Converter(num_threads=num_threads, tau=tau) if mode == "openvoice" else None
    tts = SupertonicTts(total_step=total_step, num_threads=num_threads, converter=conv)
    tts.load()
    vbuf = EphemeralVoiceBuffer(max_speakers=MAX_SPEAKERS)
    profiles = {}

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd", "")
            req_id = req.get("id", "")
            if cmd == "ping":
                resp = {"id": req_id, "ok": True, "mode": mode, "sample_rate": tts.sample_rate}
            elif cmd == "observe":
                spk = str(req.get("speaker_id", ""))
                sr = int(req.get("sample_rate", 16000))
                pcm = _decode_pcm16_b64(req.get("pcm16_b64", ""))
                if spk and pcm.size > 0:
                    vbuf.push(spk, pcm)
                    clip = vbuf.get_clip(spk, min_sec=1.0)
                    if clip is not None:
                        profiles.pop(spk, None)
                        profiles[spk] = extract_voice_profile(clip, sample_rate=sr)
                        if len(profiles) > MAX_SPEAKERS:
                            profiles.pop(next(iter(profiles)))
                resp = {"id": req_id, "ok": True}
            elif cmd == "clear_speakers":
                vbuf.clear(req.get("speaker_id") or None)
                if req.get("speaker_id"):
                    profiles.pop(req["speaker_id"], None)
                else:
                    profiles.clear()
                tts.clear_speakers(str(req.get("speaker_id") or ""))
                if conv is not None:
                    conv.clear_speakers(str(req.get("speaker_id") or ""))
                resp = {"id": req_id, "ok": True}
            elif cmd == "synthesize":
                spk = str(req.get("speaker_id", ""))
                text = str(req.get("text", ""))
                lang = str(req.get("lang", "en"))
                speed = float(req.get("speed", 1.0))
                override = str(req.get("voice", ""))
                ref_clip = vbuf.get_clip(spk, min_sec=2.0) if (conv is not None and spk) else None
                profile = profiles.get(spk)
                res = tts.synthesize(
                    text,
                    lang=lang,
                    speed=speed,
                    profile=profile,
                    ref_audio=ref_clip,
                    ref_sr=vbuf.sample_rate,
                    speaker_id=spk,
                    override_voice=override,
                )
                audio = res.audio
                if not spk:
                    fallback = "no speaker"
                elif profile is None or profile.voiced_sec < MIN_VOICED_SEC:
                    fallback = "no speech sample"
                elif conv is not None and not res.cloned:
                    fallback = "sample too short to clone"
                else:
                    fallback = ""
                if req.get("tail_sec") is not None:
                    audio = trim_silence(audio, res.sample_rate, tail_sec=float(req["tail_sec"]))
                out_sr = int(req.get("sample_rate") or res.sample_rate)
                audio = resample_audio(audio, res.sample_rate, out_sr)
                resp = {
                    "id": req_id,
                    "ok": True,
                    "sample_rate": out_sr,
                    "duration_sec": round(audio.size / out_sr, 3),
                    "matched": res.cloned
                    or (profile is not None and profile.voiced_sec >= MIN_VOICED_SEC),
                    "voice_id": res.voice_id,
                    "cloned": res.cloned,
                    "fallback": fallback,
                    "sample_sec": round(vbuf.seconds(spk), 1),
                    "rtf": res.rtf,
                    "synth_ms": res.synth_ms,
                    "pcm16_b64": _encode_pcm16_b64(audio),
                }
            elif cmd == "shutdown":
                resp = {"id": req_id, "ok": True}
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
                break
            else:
                resp = {"id": req_id, "ok": False, "error": f"unknown cmd: {cmd}"}
        except Exception as exc:
            resp = {"id": req.get("id", "") if isinstance(locals().get("req"), dict) else "", "ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()

    tts.close()
    if conv is not None:
        conv.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["supertonic", "openvoice"], default="supertonic")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--no-pin", action="store_true")
    args = ap.parse_args()
    pin = (args.mode == "supertonic") and not args.no_pin
    serve_stdio(mode=args.mode, num_threads=args.threads, total_step=args.steps, tau=args.tau, pin_ecores=pin)


if __name__ == "__main__":
    main()
