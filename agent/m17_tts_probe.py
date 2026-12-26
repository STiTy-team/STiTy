"""Speech latency through a real server (mock pipeline, CPU TTS). One command, from the repo root:

    bench/.venv/bin/python agent/m17_tts_probe.py [--modes supertonic openvoice] [--rounds 2] [--max-wait-ms 0]

--max-wait-ms 0 keeps late speech, so that every sample is timed even on a busy machine.
"""
import argparse
import asyncio
import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "server")]
MAIN = Path(sys.executable).parents[3]
TTS_PYTHON = MAIN / "core/components/transcription/cohere/.venv/bin/python"

SHORT = {"en":["Okay, thanks.","I will send it tomorrow.","Where is the station?","That sounds good to me.","Can we start now?","Please wait a moment."],
"ko":["네, 알겠습니다.","금요일까지 보내드릴게요.","역이 어디에 있나요?","저는 좋습니다.","지금 시작할까요?","잠시만 기다려 주세요."]}
LONG = {"en":["I think we should probably move the meeting to next Thursday because the room is not free.",
"The population was 3,400,000 in 2024, and Dr. Kim expects it to grow by 2.5 percent every year.",
"Yesterday I went to a small cafe near the station, and the coffee there was much better than I expected.",
"If you have any questions about the schedule, please call me before 5 p.m. and I will explain everything.",
"We finished the first part of the project last week. The second part will probably take about two more months.",
"My sister lives in Busan with her two children, so we usually visit them during the summer holidays."],
"ko":["회의실이 비어 있지 않아서 다음 주 목요일로 회의를 옮기는 게 좋을 것 같습니다.",
"2024년 인구는 3,400,000명이었고, 김 박사님은 매년 2.5퍼센트씩 늘어날 것으로 예상합니다.",
"어제 역 근처에 있는 작은 카페에 갔는데, 커피가 생각했던 것보다 훨씬 맛있었어요.",
"일정에 대해 궁금한 점이 있으시면 오후 5시 전에 전화 주세요. 제가 전부 설명해 드리겠습니다.",
"지난주에 프로젝트의 첫 번째 부분을 끝냈습니다. 두 번째 부분은 두 달 정도 더 걸릴 것 같아요.",
"제 여동생은 두 아이와 함께 부산에 살고 있어서, 우리는 보통 여름 휴가 때 찾아갑니다."]}


def load():
    return f"load {os.getloadavg()[0]:.1f}"


def pct(values, p):
    return float(np.percentile(values, p))


class Client:
    def __init__(self, port, out):
        self.port, self.out = port, out

    async def open(self):
        self.ws = await websockets.connect(f"ws://localhost:{self.port}/api/v1/ws", max_size=None)
        await self.ws.send(json.dumps({"type": "start", "lang": "ko", "targetLang": "en"}))
        while (ready := json.loads(await self.ws.recv()))["type"] != "ready":
            pass
        return ready

    async def say(self, uid, text, lang):
        t = time.perf_counter()
        await self.ws.send(json.dumps({"type": "speak", "utteranceId": uid, "text": text, "language": lang, "rate": 1.0}))
        got, pcm, spoken = [], b"", ""
        while True:
            m = json.loads(await asyncio.wait_for(self.ws.recv(), 30))
            if m.get("utteranceId") != uid:
                continue
            now = time.perf_counter() - t
            if m["type"] == "speech_failed":
                return {"uid": uid, "failed": m["reason"], "ms": round(now * 1000)}
            assert m["seq"] == len(got) and m["sampleRate"] == 24000
            piece = base64.b64decode(m["audio"])
            pcm += piece
            spoken += m["text"]
            got.append((now, len(piece) / 48000))
            if m["last"]:
                break
        assert spoken == text
        end, gap = got[0][0], 0.0
        for at, length in got:
            gap = max(gap, at - end)
            end = max(end, at) + length
        audio = np.frombuffer(pcm, np.int16) / 32768
        with wave.open(str(self.out / f"{uid}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
            w.writeframes(pcm)
        dur = len(audio) / 24000
        return {"uid": uid, "first_ms": got[0][0] * 1000, "total_ms": now * 1000, "audio_sec": dur, "rtf": now / dur,
                "rms": float(np.sqrt((audio**2).mean())), "chars_per_sec": len(text) / dur, "clauses": len(got), "gap_ms": gap * 1000}


async def measure(port, out, rounds):
    one, two = Client(port, out), Client(port, out)
    print("ready.speech", (await one.open())["speech"], load())
    for kind, texts in (("short", SHORT), ("long", LONG)):
        for lang in ("en", "ko"):
            rows = [await one.say(f"{kind}-{lang}-{r}{i}", x, lang) for r in range(rounds) for i, x in enumerate(texts[lang])]
            ok = [r for r in rows if "failed" not in r]
            print(f"{kind} {lang}: n={len(rows)} spoken={len(ok)} not spoken={[(r['failed'], r['ms']) for r in rows if 'failed' in r]} {load()}")
            for key in ("first_ms", "total_ms", "audio_sec", "rtf", "rms", "chars_per_sec", "clauses", "gap_ms") if ok else ():
                v = [r[key] for r in ok]
                print(f"   {key:13} median {pct(v, 50):8.3f}  p90 {pct(v, 90):8.3f}  min {min(v):8.3f}  max {max(v):8.3f}  {load()}")
    await two.open()

    async def many(client, name):
        return [await client.say(f"two-{name}-{i}", x, "en") for i, x in enumerate(LONG["en"])]

    both = await asyncio.gather(many(one, "a"), many(two, "b"))
    print("two phones at once, first ms:", [[round(r["first_ms"]) if "first_ms" in r else r["failed"] for r in rows] for rows in both], load())
    await one.ws.send(json.dumps({"type": "speak", "utteranceId": "x", "text": LONG["en"][4], "language": "en"}))
    await asyncio.sleep(0.2)
    await one.ws.send(json.dumps({"type": "stop_speaking"}))
    print("after stop:", await one.say("after-stop", "Next one.", "en"), load())
    print("unknown language:", await one.say("bad", "hi", "xx"))
    text = urllib.request.urlopen(f"http://localhost:{port}/api/v1/metrics").read().decode()
    print("\n".join(x for x in text.splitlines() if ("speech" in x or "tts" in x) and "bucket" not in x and x[0] != "#"))


async def match_voices(mode):
    from core.components.registry import Transcribed
    from core.components.tts.client import SubprocessTtsClient
    from core.components.tts.voice_profile import extract_voice_profile
    from core.utils.audio import MultiChannelAudio

    from app.config import TtsSettings
    from app.models.conversation import Inbox
    from app.models.conversation.events import SegmentTimeline
    from app.services.speech import RoomVoices, SpeechService

    def decode(b64):
        return np.frombuffer(base64.b64decode(b64), np.int16).astype(np.float32) / 32768

    source, clips = SubprocessTtsClient(python_bin=TTS_PYTHON), {}
    for speaker, voice in (("Speaker 1", "M1"), ("Speaker 2", "F5")):
        clips[speaker] = decode(source.synthesize(LONG["en"][2], voice=voice, sample_rate=16000)["pcm16_b64"])
    source.close()
    service = SpeechService(TtsSettings(enabled=True, mode=mode, match_speaker=True, python_bin=TTS_PYTHON, max_wait_ms=0))
    await service.start()
    room, timeline, at = RoomVoices(service), SegmentTimeline("R"), 0.0
    for speaker, clip in clips.items():
        start = timeline._started_at = at
        for i in range(0, len(clip) - 3200, 3200):
            room.hear(MultiChannelAudio(("p",), clip[None, i : i + 3200], at))
            at += 0.2
        room.learn([timeline.stamp(Transcribed("x", "en", "dot", at, at, speaker=speaker), start, at)])
    for speaker in (*clips, "Speaker 9"):
        inbox = Inbox()
        service.speak(speaker, inbox, utterance_id="1", text="Let us meet at the station tomorrow.", language="en", voice=room.key(speaker))
        reply = await inbox.get()
        pitch = extract_voice_profile(clips[speaker], 16000).f0_median_hz if speaker in clips else None
        spoken = extract_voice_profile(decode(reply.audio), 24000).f0_median_hz if hasattr(reply, "audio") else reply.reason
        print(f"voice match {mode} {speaker}: sample pitch {pitch} Hz, spoken pitch {spoken} Hz {load()}")
    room.close()
    await service.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["supertonic", "openvoice"])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-wait-ms", type=int, default=1500)
    ap.add_argument("--port", type=int, default=18931)
    ap.add_argument("--out", type=Path, default=Path("/tmp/m17_tts_probe"))
    args = ap.parse_args()
    for mode in args.modes:
        out = args.out / mode
        out.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONPATH": "server:.", "STITY_SERVER__PORT": str(args.port), "STITY_TTS__ENABLED": "true",
               "STITY_TTS__MODE": mode, "STITY_TTS__MAX_WAIT_MS": str(args.max_wait_ms), "STITY_TTS__PYTHON_BIN": str(TTS_PYTHON)}
        command = ["uv", "run", "--project", str(MAIN / "bench"), "--no-sync", "--with", "dependency-injector",
                   "--with", "pyfiglet", "--with", "qrcode", "python", "-m", "app"]
        print(f"== {mode} {load()} wavs in {out}", flush=True)
        with open(out / "server.log", "w") as log:
            server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True)
            try:
                for _ in range(120):
                    try:
                        urllib.request.urlopen(f"http://localhost:{args.port}/api/v1/healthz").close()
                        break
                    except OSError:
                        time.sleep(1)
                asyncio.run(measure(args.port, out, args.rounds))
            finally:
                os.killpg(server.pid, signal.SIGINT)
                server.wait(30)
        asyncio.run(match_voices(mode))


if __name__ == "__main__":
    main()
