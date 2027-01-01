import argparse
import base64
import contextlib
import json
import os
import sys

import numpy as np

from .base import resample_audio, trim_silence
from .supertonic import SupertonicTts
from .voice_profile import EphemeralVoiceBuffer, extract_voice_profile


MAX_SPEAKERS = 32
MIN_VOICED_SEC = 0.4


def _decode_pcm16_b64(payload: str) -> np.ndarray:
    raw = base64.b64decode(payload)
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _encode_pcm16_b64(audio: np.ndarray) -> str:
    clipped = np.clip(audio, -1.0, 1.0)
    return base64.b64encode((clipped * 32767.0).astype(np.int16).tobytes()).decode("ascii")


def serve_stdio(*, num_threads: int, total_step: int) -> None:
    with contextlib.suppress(OSError):
        os.nice(10)
    tts = SupertonicTts(total_step=total_step, num_threads=num_threads)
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
                resp = {"id": req_id, "ok": True, "sample_rate": tts.sample_rate}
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
                resp = {"id": req_id, "ok": True}
            elif cmd == "synthesize":
                spk = str(req.get("speaker_id", ""))
                text = str(req.get("text", ""))
                lang = str(req.get("lang", "en"))
                speed = float(req.get("speed", 1.0))
                override = str(req.get("voice", ""))
                profile = profiles.get(spk)
                res = tts.synthesize(
                    text,
                    lang=lang,
                    speed=speed,
                    profile=profile,
                    speaker_id=spk,
                    override_voice=override,
                )
                audio = res.audio
                if not spk:
                    fallback = "no speaker"
                elif profile is None or profile.voiced_sec < MIN_VOICED_SEC:
                    fallback = "no speech sample"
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
                    "matched": profile is not None and profile.voiced_sec >= MIN_VOICED_SEC,
                    "voice_id": res.voice_id,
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()
    serve_stdio(num_threads=args.threads, total_step=args.steps)


if __name__ == "__main__":
    main()
