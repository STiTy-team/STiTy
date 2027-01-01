"""Cut each downloaded recording to its excerpt and split the excerpt into speech turns with Silero.

usage: cut_turns.py WORK_DIR [video ids]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

SR = 16000
EXCERPT_SEC, INTRO_SEC = 120.0, 30.0
START_SHARES, MIN_SPEECH_SHARE = (0.2, 0.45, 0.7), 0.35
MAX_TURN_SEC, JOIN_GAP_SEC, PAD_SEC = 12.0, 0.35, 0.15


def decode(path, start, length):
    done = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(length), "-i", str(path), "-ac", "1",
                           "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True)
    return np.clip(np.frombuffer(done.stdout, np.float32), -1, 1)


def excerpts(total):
    if total <= EXCERPT_SEC + INTRO_SEC:
        return [(0.0, total)]
    starts = [min(max(INTRO_SEC, total * share), total - EXCERPT_SEC) for share in START_SHARES]
    return [(a, a + EXCERPT_SEC) for a in starts]


def speech_sec(spans):
    return sum(e - s for s, e in spans)


def turns(audio, model):
    raw = get_speech_timestamps(torch.from_numpy(audio), model, sampling_rate=SR, min_silence_duration_ms=250,
                                max_speech_duration_s=MAX_TURN_SEC, return_seconds=True)
    out = []
    for s in raw:
        if out and s["start"] - out[-1][1] < JOIN_GAP_SEC and s["end"] - out[-1][0] <= MAX_TURN_SEC:
            out[-1][1] = s["end"]
        else:
            out.append([s["start"], s["end"]])
    total = len(audio) / SR
    padded = []
    for k, (a, b) in enumerate(out):
        before = out[k - 1][1] if k else 0.0
        after = out[k + 1][0] if k + 1 < len(out) else total
        padded.append((max(0.0, a - min(PAD_SEC, (a - before) / 2)), min(total, b + min(PAD_SEC, (after - b) / 2))))
    return padded


def main():
    data = Path(sys.argv[1])
    wanted = set(sys.argv[2:])
    (data / "audio").mkdir(exist_ok=True)
    (data / "turns").mkdir(exist_ok=True)
    torch.set_num_threads(2)
    listed = [line.split("\t") for line in (Path(__file__).parent / "shortlist.tsv").read_text().splitlines()]
    nonspeech = {row[0] for row in listed if row[1] == "nonspeech"}
    model = load_silero_vad()
    for src in sorted(data.glob("raw/*")):
        video_id = src.name.split(".")[0]
        if src.suffix not in (".webm", ".m4a", ".opus", ".mp4") or (wanted and video_id not in wanted):
            continue
        out = data / "turns" / f"{video_id}.json"
        if out.exists():
            continue
        total = json.loads((data / "raw" / f"{video_id}.info.json").read_text())["duration"]
        best = None
        for a, b in excerpts(float(total)):
            audio = decode(src, a, b - a)
            spans = turns(audio, model)
            if best is None or speech_sec(spans) > speech_sec(best[3]):
                best = a, b, audio, spans
            if speech_sec(spans) >= MIN_SPEECH_SHARE * (b - a) or video_id in nonspeech:
                break
        a, b, audio, spans = best
        sf.write(str(data / "audio" / f"{video_id}.wav"), audio, SR, format="WAV", subtype="PCM_16")
        out.write_text(json.dumps({"id": video_id, "excerpt": [round(a, 3), round(b, 3)],
                                   "turns": [[round(s, 3), round(e, 3)] for s, e in spans]}))
        print(video_id, round(b - a, 1), len(spans), round(sum(e - s for s, e in spans), 1), flush=True)


main()
