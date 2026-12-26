"""How loud our own speech is in a phone's microphone, from one session recording.

Usage: python agent/m30_phone_echo.py server/logs/recordings/<date>/<time>-<participant id>
See agent/PHONE_TEST.md for how to make the recording.
"""
import json, sys, wave
from pathlib import Path
import numpy as np

TAIL, FRAME, MAX_SPREAD_DB = 0.4, 0.05, 12.0


def clock(text):
    return sum(float(x) * 60**i for i, x in enumerate(reversed(str(text).split(":"))))


def measure(folder):
    with wave.open(str(folder / "audio.wav")) as f:
        rate, mic = f.getframerate(), np.frombuffer(f.readframes(f.getnframes()), np.int16) / 32768.0
    size = int(rate * FRAME)
    power = np.array([np.mean(mic[i : i + size] ** 2) for i in range(0, len(mic) - size, size)])
    at = np.arange(len(power)) * FRAME
    playing, people = np.zeros(len(power), bool), np.zeros(len(power), bool)
    until, clips = 0.0, 0
    for event in map(json.loads, open(folder / "events.jsonl")):
        m = event["message"]
        if event["direction"] != "out":
            continue
        if m["type"] == "speech" and m.get("audioSeconds"):
            start = max(until, event["audioSeconds"])
            until, clips = start + m["audioSeconds"], clips + 1
            playing |= (at >= start) & (at < until + TAIL)
        elif m["type"] == "final" and m["original"].strip():
            people |= (at >= clock(m["start"])) & (at < clock(m["end"]))
    quiet = power[~playing & ~people]
    if not clips or not people.any() or quiet.size < 20:
        sys.exit("need spoken translations, at least one recognized line and a few quiet seconds in the recording")
    floor = max(float(np.median(quiet)), 1e-9)
    loud = lambda mask: np.percentile(power[mask], 75)
    db = lambda ratio: 10 * np.log10(max(ratio, 1e-6))
    person = loud(people & ~playing) - floor
    edges = np.flatnonzero(np.diff(np.concatenate([[0], playing.astype(int), [0]])))
    each = [np.percentile(power[a:b], 75) for a, b in zip(edges[::2], edges[1::2]) if (b - a) * FRAME >= 1.0]
    if len(each) < 4:
        sys.exit("need at least four separate spoken translations")
    levels = [db(p / person) for p in each]
    spread = np.percentile(levels, 90) - np.percentile(levels, 10)
    echo = np.median(each) - floor
    return dict(clips=clips, stretches=len(each), playing_sec=round(float(playing.sum() * FRAME), 1), person_sec=round(float((people & ~playing).sum() * FRAME), 1),
                person_over_noise_db=round(db(person / floor), 1), echo_over_noise_db=round(db(max(echo, 0) / floor), 1),
                echo_against_person_db=round(db(max(echo, 0) / person), 1), spread_between_clips_db=round(spread, 1))


if __name__ == "__main__":
    result = measure(Path(sys.argv[1]))
    print(json.dumps(result, indent=1))
    if result["spread_between_clips_db"] > MAX_SPREAD_DB:
        sys.exit("NOT USABLE: some clips are much louder than others, so someone probably spoke while the phone did. Record step 1 again.")
    level = result["echo_against_person_db"]
    print("echo is not above the room noise" if result["echo_over_noise_db"] < 0 else f"echo is {-level} dB quieter than the person" if level < 0 else f"echo is {level} dB louder than the person")
