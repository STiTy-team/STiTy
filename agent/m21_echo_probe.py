"""M21: does the server recognise its own spoken translation when the microphone hears it?
Everything runs on the CPU and costs nothing. Three steps, two environments:
  bench/.venv/bin/python agent/m21_echo_probe.py build    synthesize speech, simulate loudspeaker, room, noise
  cohere/.venv/bin/python agent/m21_echo_probe.py asr     the shipped recognizer's weights, float32 on the CPU
  bench/.venv/bin/python agent/m21_echo_probe.py score    thresholds from scenes 1-2, results from scenes 5-6
Output: agent/logs/m21/ (wavs, manifest.jsonl, asr.jsonl, features.jsonl, report.json)."""

import json
import os
import sys
import time
import wave
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "agent/logs/m21"
DATA = Path(os.environ.get("STITY_DATA_ROOT", Path.home() / "Desktop/projects/skkai/datasets")).expanduser()
NS = DATA / "northstar-260928"
SR = 16000
SPLIT = {"scene1": "tune", "scene2": "tune", "scene5": "test", "scene6": "test"}
VOICES = {"tune": ["M1", "M2", "F1", "F2"], "test": ["M3", "M4", "M5", "F3", "F4", "F5"]}
ROOMS = {
    "tune": ["hall/arvedi_S0_A105_cap1", "hall/arvedi_S0_A406_cap1", "restaurant/mit_h093", "restaurant/mit_h114", "restaurant/mit_h130"],
    "test": ["hall/arvedi_S0_A306_cap1", "hall/arvedi_S0_A506_cap1", "restaurant/mit_h155", "restaurant/mit_h164", "restaurant/mit_h196"],
}
NOISE = {"tune": ["ch01", "ch06"], "test": ["ch11", "ch16"]}
ENROL = {
    "en": "The train to the airport leaves every twenty minutes, so there is no need to hurry this morning.",
    "ko": "공항으로 가는 기차는 이십 분마다 출발하니까 오늘 아침에는 서두르지 않으셔도 됩니다.",
}


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        return np.frombuffer(w.readframes(-1), np.int16).astype(np.float32) / 32768.0


def write_wav(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def loudness(x):
    x = x[np.abs(x) > 1e-5]
    return float(np.sqrt(np.mean(x * x))) if x.size else 1e-9


def dev_lines():
    keep = []
    for raw in open(NS / "manifest.jsonl"):
        item = json.loads(raw)
        if item["group"] in SPLIT:
            item["split"] = SPLIT[item["group"]]
            keep.append(item)
    return keep


def loudspeaker(x, rng):
    from scipy.signal import butter, iirpeak, lfilter, sosfilt

    low, high = rng.uniform(250, 600), rng.uniform(5500, 7500)
    y = sosfilt(butter(3, [low, high], "bandpass", fs=SR, output="sos"), x)
    for _ in range(2):
        b, a = iirpeak(rng.uniform(700, 4500), rng.uniform(2, 6), fs=SR)
        y = y + rng.uniform(0.3, 1.2) * lfilter(b, a, y)
    drive = rng.uniform(0.5, 3.0)
    y = y / (np.max(np.abs(y)) + 1e-9)
    return (np.tanh(drive * y + 0.1 * drive * y * y) / np.tanh(drive)).astype(np.float32), drive


def in_room(x, response, direct_db):
    from scipy.signal import fftconvolve

    response = response[int(np.argmax(np.abs(response))):]
    tail = response.copy()
    tail[: int(0.0025 * SR)] = 0
    wet = fftconvolve(x, tail)[: x.size + int(0.4 * SR)]
    dry = np.pad(x, (0, wet.size - x.size))
    return dry + wet * (loudness(dry) / loudness(wet)) * 10 ** (-direct_db / 20)


def clock_drift(x, ppm):
    at = np.arange(int(x.size / (1 + ppm * 1e-6))) * (1 + ppm * 1e-6)
    return np.interp(at, np.arange(x.size), x)


def canceller_residual(x, rng):
    """A crude stand-in for what a phone's own echo canceller leaves: patchy, band by band, 6-30 dB down."""
    from scipy.ndimage import gaussian_filter, zoom
    from scipy.signal import istft, stft

    _, _, s = stft(x, SR, nperseg=512)
    rough = rng.standard_normal((18, max(2, s.shape[1] // 6)))
    smooth = zoom(rough, (s.shape[0] / rough.shape[0], s.shape[1] / rough.shape[1]), order=1)
    smooth = np.resize(smooth, s.shape)
    gain = 10 ** (np.clip(-18 + 8 * smooth, -30, -6) / 20)
    phase = np.exp(1j * gaussian_filter(rng.standard_normal(s.shape), 2) * 4)
    return istft(s * gain * phase, SR, nperseg=512)[1][: x.size].astype(np.float32)


def speaker_of(l):
    return f"{l['group']}-{l['speaker']}"


_tts = {}


def synthesize(job):
    """One clip. The noise the synthesizer starts from is seeded per clip, so a rebuild gives the same audio."""
    from scipy.signal import resample_poly
    from core.components.tts.openvoice import OpenVoiceV2Converter
    from core.components.tts.supertonic import SupertonicTts

    n, text, lang, voice, speed, profile, reference = job
    if not _tts:
        _tts["plain"] = SupertonicTts(num_threads=2)
        _tts["clone"] = SupertonicTts(num_threads=2, converter=OpenVoiceV2Converter(num_threads=2))
    np.random.seed(n)
    kind, _, who = voice.partition(":")
    args = dict(lang=lang, speed=speed)
    if kind == "preset":
        r = _tts["plain"].synthesize(text, override_voice=who, **args)
    elif kind == "matched":
        r = _tts["plain"].synthesize(text, profile=profile, **args)
    else:
        r = _tts["clone"].synthesize(text, profile=profile, ref_audio=reference, ref_sr=SR, speaker_id=who, **args)
        assert r.cloned
    g = int(np.gcd(SR, r.sample_rate))
    x = resample_poly(r.audio, SR // g, r.sample_rate // g)
    path = OUT / f"spoken/{n:04d}.wav"
    write_wav(path, x * min(1.0, 0.9 / (np.max(np.abs(x)) + 1e-9)))
    return {"id": n, "text": text, "lang": lang, "voice": voice, "speed": speed, "audio": str(path.relative_to(OUT))}


def build():
    import multiprocessing as mp

    import soundfile as sf
    from core.components.tts.voice_profile import extract_voice_profile

    started = time.time()
    rng = np.random.default_rng(21)
    OUT.mkdir(parents=True, exist_ok=True)
    rooms = {n: sf.read(DATA / f"augment/room/{n}.wav")[0] for s in ROOMS.values() for n in s}
    cafe = {n: read_wav(DATA / f"augment/noise/cafe/demand_scafe_{n}.wav") for s in NOISE.values() for n in s}
    scenes = {g: read_wav(NS / f"audio/{g}.wav") for g in SPLIT}
    lines = dev_lines()
    human = {l["id"]: scenes[l["group"]][int(l["offset"] * SR): int((l["offset"] + l["duration"]) * SR)] for l in lines}
    clips = {}
    for l in lines:
        clips.setdefault(speaker_of(l), []).append(human[l["id"]])
    voice_ref = {who: np.concatenate(c)[: 12 * SR] for who, c in clips.items()}
    profile = {who: extract_voice_profile(x, SR) for who, x in voice_ref.items()}

    jobs, spoken = {}, {}

    def want(text, lang, voice):
        key = (voice, lang, text)
        if key not in jobs:
            kind, _, who = voice.partition(":")
            jobs[key] = (len(jobs), text, lang, voice, float(rng.choice([1.0, 1.15, 1.3])),
                         profile.get(who), voice_ref.get(who) if kind == "clone" else None)
        return key

    def speak(text, lang, voice):
        entry = spoken[(voice, lang, text)]
        return entry, read_wav(OUT / entry["audio"])

    for v in VOICES["tune"] + VOICES["test"]:
        for lang, text in ENROL.items():
            want(text, lang, f"preset:{v}")
    for who in voice_ref:
        for kind in ("matched", "clone"):
            for lang, text in ENROL.items():
                want(text, lang, f"{kind}:{who}")

    def pick_voice(l):
        kind = rng.choice(["preset", "matched", "clone"], p=[0.5, 0.25, 0.25])
        return f"preset:{rng.choice(VOICES[l['split']])}" if kind == "preset" else f"{kind}:{speaker_of(l)}"

    echoes, same_words, pool = {}, {}, {"tune": [], "test": []}
    for l in lines:
        for lang in ("en", "ko"):
            text = l["reference"]["translations"][lang]
            echoes[l["id"], lang] = [want(text, lang, pick_voice(l)) for _ in range(2)]
            pool[l["split"]].append((l["id"], echoes[l["id"], lang][0]))
        said, lang = l["reference"]["transcript"], l["src_lang"]
        voices = {"preset": f"preset:{rng.choice(VOICES[l['split']])}", "matched": f"matched:{speaker_of(l)}", "clone": f"clone:{speaker_of(l)}"}
        same_words[l["id"]] = {kind: want(said, lang, v) for kind, v in voices.items()}
    with mp.get_context("spawn").Pool(int(os.environ.get("M21_WORKERS", 8))) as workers:
        for key, entry in zip(jobs, workers.imap(synthesize, jobs.values(), chunksize=2)):
            spoken[key] = entry
            if entry["id"] % 100 == 0:
                print(f"{entry['id']}/{len(jobs)} clips, {time.time() - started:.0f} s", flush=True)

    def another(l):
        options = [key for line, key in pool[l["split"]] if line != l["id"]]
        voice, lang, text = options[rng.integers(len(options))]
        return speak(text, lang, voice)

    def play(x, l, path):
        y, drive = loudspeaker(x, rng)
        room = str(rng.choice(ROOMS[l["split"]]))
        direct = rng.uniform(-3, 4) if path == "across_room" else rng.uniform(8, 16)
        y = in_room(y, rooms[room], direct)
        ppm = 0.0
        if path == "across_room":
            ppm = float(rng.uniform(-100, 100))
            y = clock_drift(y, ppm)
        if path == "canceller":
            y = canceller_residual(y, rng)
        return y.astype(np.float32), {"room": room, "direct_db": round(direct, 1), "drive": round(drive, 2), "ppm": round(ppm)}

    def noise_like(n, l):
        src = cafe[str(rng.choice(NOISE[l["split"]]))]
        at = rng.integers(src.size - n)
        return src[at: at + n]

    manifest = open(OUT / "manifest.jsonl", "w")
    count = 0

    def save(kind, l, mic, refs, human_text, **info):
        nonlocal count
        name = f"mic/{count:05d}.wav"
        mic = mic + 0.0006 * rng.standard_normal(mic.size).astype(np.float32)
        write_wav(OUT / name, mic)
        row = {"id": f"{count:05d}", "audio": str(OUT / name), "kind": kind, "line": l["id"], "split": l["split"],
               "human_text": human_text, "seconds": round(mic.size / SR, 3), "rms": round(loudness(mic), 4),
               "refs": refs, "info": info}
        row["text"] = human_text or " ".join(r["text"] for r in refs if r["played"])
        manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
        count += 1

    def ref(entry, start, seconds, played):
        """`sent` is when the server hands the audio over; the phone starts it 0.1-3 s later."""
        return {**entry, "sent": round(start - float(rng.uniform(0.1, 3.0)), 3), "start": round(start, 3),
                "seconds": round(seconds, 3), "played": played}

    def earlier(l, before):
        out, end = [], before
        for _ in range(int(rng.integers(1, 3))):
            entry, x = another(l)
            end -= float(rng.uniform(0.2, 1.5)) + x.size / SR
            out.append(ref(entry, end, x.size / SR, False))
        return out

    pad = int(0.25 * SR)
    for l in lines:
        for lang in ("en", "ko"):
            for i, path in enumerate(("phone", "phone_noise", "across_room", "canceller")):
                voice, _, text = echoes[l["id"], lang][i % 2]
                entry, x = speak(text, lang, voice)
                seconds = x.size / SR
                part = str(rng.choice(["whole", "head", "tail", "two"], p=[0.55, 0.15, 0.15, 0.15]))
                if seconds < 2 and part in ("head", "tail"):
                    part = "whole"
                y, info = play(x, l, path)
                refs, first = [], 0.0
                if part == "two":
                    entry2, x2 = another(l)
                    y2, _ = play(x2, l, path)
                    gap = int(rng.uniform(0.1, 0.4) * SR)
                    at2 = x.size + gap
                    both = np.zeros(max(y.size, at2 + y2.size), np.float32)
                    both[: y.size] += y
                    both[at2: at2 + y2.size] += y2 * loudness(y) / loudness(y2)
                    y = both
                    refs.append(ref(entry2, pad / SR + at2 / SR, x2.size / SR, True))
                elif part == "head":
                    y = y[: int(rng.uniform(0.4, 0.7) * x.size)]
                elif part == "tail":
                    cut = int(rng.uniform(0.3, 0.6) * x.size)
                    y, first = y[cut:], -cut / SR
                level = float(rng.choice([-20, -28, -36]) if path != "canceller" else rng.choice([-30, -38]))
                y = np.pad(y, (pad, pad)) * 10 ** (level / 20) / loudness(y)
                snr = None
                if path == "phone_noise":
                    snr = float(rng.choice([0, 5, 15]))
                    n = noise_like(y.size, l)
                    y = y + n * 10 ** ((level - snr) / 20) / loudness(n)
                refs.append(ref(entry, pad / SR + first, seconds, True))
                refs += earlier(l, pad / SR + first)
                save("echo", l, y, refs, "", path=path, part=part, level=level, snr=snr, voice=entry["voice"].split(":")[0], lang=lang, **info)

    for l in lines:
        h = human[l["id"]]
        lang, said = l["src_lang"], l["reference"]["transcript"]
        who = speaker_of(l)
        for name, db in (("natural", 0), ("quiet", -12)):
            refs = {}
            before = -float(rng.uniform(0.1, 1.0))
            entry, x = another(l)
            refs["unrelated"] = [ref(entry, before - x.size / SR, x.size / SR, False)] + earlier(l, before - x.size / SR)
            for kind in ("preset", "matched", "clone"):
                entry, x = speak(said, lang, same_words[l["id"]][kind][0])
                refs[f"same_words_{kind}"] = [ref(entry, before - x.size / SR, x.size / SR, False)] + earlier(l, before - x.size / SR)
            for context, r in refs.items():
                save("human", l, h * 10 ** (db / 20), r, said, loudness=name, context=context, lang=lang)

        def over(h, echo, start, ehr):
            n = max(h.size, start + echo.size) - min(0, start)
            lead = -min(0, start)
            mic = np.zeros(n + 2 * pad, np.float32)
            mic[pad + lead: pad + lead + h.size] += h
            at = pad + lead + start
            mic[at: at + echo.size] += echo * loudness(h) / loudness(echo) * 10 ** (ehr / 20)
            return mic * min(1.0, 0.95 / np.max(np.abs(mic))), at / SR

        for ehr in (-10, 0, 10):
            entry, x = another(l)
            y, info = play(x, l, "phone")
            start = int(rng.uniform(-min(2.0, 0.6 * x.size / SR), 0.5 * h.size / SR) * SR)
            mic, at = over(h, y, start, ehr)
            save("double", l, mic, [ref(entry, at, x.size / SR, True)] + earlier(l, at), said, ehr=ehr, lang=lang, voice=entry["voice"].split(":")[0], **info)
        entry, x = speak(said, lang, f"{rng.choice(['matched', 'clone'])}:{who}")
        y, info = play(x, l, "phone")
        mic, at = over(h, y, -int(rng.uniform(0.3, 1.0) * SR), 0)
        save("along", l, mic, [ref(entry, at, x.size / SR, True)] + earlier(l, at), said, ehr=0, lang=lang, voice=entry["voice"].split(":")[0], **info)

        entry, x = another(l)
        y, info = play(x, l, "phone")
        cut = max(0, x.size - int(rng.uniform(0.8, 2.5) * SR))
        mic, at = over(h, y[cut:], -(y.size - cut) + int(0.2 * SR), 0)
        save("tail_then_human", l, mic, [ref(entry, at - cut / SR, x.size / SR, True)] + earlier(l, at), said, ehr=0, lang=lang, voice=entry["voice"].split(":")[0], **info)

        entry, x = speak(said, lang, f"{rng.choice(['matched', 'clone'])}:{who}")
        y, info = play(x, l, "phone")
        mic, at = over(h, y, -y.size - int(rng.uniform(0.1, 0.6) * SR), 0)
        cut = int(rng.uniform(0, 0.7) * x.size)
        save("echo_then_repeat", l, mic[cut:], [ref(entry, at - cut / SR, x.size / SR, True)] + earlier(l, at), said, ehr=0, lang=lang, voice=entry["voice"].split(":")[0], **info)
    manifest.close()
    (OUT / "spoken.json").write_text(json.dumps(list(spoken.values()), ensure_ascii=False))
    print(f"{count} cases, {len(spoken)} synthesized clips, {time.time() - started:.0f} s")


def recognizer_key(row):
    return f"{row['line']}-{row['info']['loudness']}" if row["kind"] == "human" else row["id"]


def asr():
    """One process; the measured half (scenes 5-6) first, then the other half, plain echo last. Continues where an earlier run stopped."""
    import torch

    sys.path.insert(0, str(ROOT / "core/components/transcription/cohere"))
    from worker import CohereModel

    torch.set_num_threads(int(os.environ.get("M21_THREADS", 6)))
    model = CohereModel("CohereLabs/cohere-transcribe-2.0", "cpu")
    target = OUT / "asr.jsonl"
    done = {json.loads(l)["key"] for l in open(target)} if target.exists() else set()
    keys = {}
    for row in map(json.loads, open(OUT / "manifest.jsonl")):
        keys.setdefault(recognizer_key(row), (0 if row["split"] == "test" else 2 if row["kind"] == "echo" else 1, row["audio"]))
    order = np.random.default_rng(0).permutation(sorted(keys))
    todo = [k for k in sorted(order, key=lambda k: keys[k][0]) if k not in done]
    with open(target, "a", buffering=1) as f:
        for i, key in enumerate(todo):
            t = time.time()
            words, _, lang = model.hypothesis_in(read_wav(keys[key][1]), ["en", "ko"], [], False, 0.0, 2)
            f.write(json.dumps({"key": str(key), "text": " ".join(w for w, _ in words), "lang": lang, "sec": round(time.time() - t, 2)}, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                print(f"{i}/{len(todo)}, load {os.getloadavg()[0]:.0f}", flush=True)


_loaded = {}


def old_fusion():
    """The three-clue rule this work replaced, read from history so the comparison can be repeated."""
    import subprocess
    import types

    source = subprocess.run(["git", "show", "c1206fba:core/components/echo/fusion.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    module = sys.modules["old_echo_fusion"] = types.ModuleType("old_echo_fusion")
    exec(source, module.__dict__)
    return module


def features(job):
    from core.components.echo.reference import EchoDetector, heard_in, least_heard_stretch, letters_of
    from core.components.transcription.cohere.speaker import CamPlusEmbedder

    row, text, enrolled = job
    if not _loaded:
        _loaded.update(embedder=CamPlusEmbedder(num_threads=1), fusion=old_fusion().ThreeClueEchoFusion)
    x = read_wav(row["audio"])
    end = x.size / SR
    refs = sorted(row["refs"], key=lambda r: r["sent"])
    detector, fusion = EchoDetector(), _loaded["fusion"]()
    for r in refs:
        detector.note_spoken(r["text"], read_wav(OUT / r["audio"]), SR, r["sent"], r["voice"])
        fusion.mark_tts_spoken(r["text"], r["start"] + r["seconds"], r["voice"], np.array(enrolled[f"{r['voice']}|{r['lang']}"]))
    tic = time.perf_counter()
    d = detector.is_echo(text, x, 0.0, end)
    ms = (time.perf_counter() - tic) * 1000
    vector = _loaded["embedder"].embed(x)
    voice = fusion.voices.max_similarity(vector)[0]
    active = any(r["start"] < end and r["start"] + r["seconds"] > 0 for r in refs)
    old = fusion.evaluate(now_sec=end, tts_active=active, chunk_rms=loudness(x), speaker_embedding=vector, asr_text=text)
    early = _loaded["fusion"]()
    for r in refs:
        early.mark_tts_spoken(r["text"], r["start"] + r["seconds"], r["voice"], np.array(enrolled[f"{r['voice']}|{r['lang']}"]))
    at_start = early.evaluate(now_sec=0.0, tts_active=active, chunk_rms=loudness(x), speaker_embedding=vector, asr_text=text)
    heard = heard_in(letters_of(text), letters_of(" ".join(r["text"] for r in refs)))
    stretch = least_heard_stretch(letters_of(text), letters_of(" ".join(r["text"] for r in refs)))
    human, got = letters_of(row["human_text"]), 0.0
    if human:
        from difflib import SequenceMatcher

        blocks = SequenceMatcher(None, human, letters_of(text), autojunk=False).get_matching_blocks()
        got = sum(b.size for b in blocks if b.size >= 3) / len(human)
    return {k: row[k] for k in ("id", "kind", "line", "split", "info", "seconds")} | {
        "asr": text, "letters": len(letters_of(text)), "audio": d.audio_match, "covered": d.covered, "heard": heard, "stretch": stretch,
        "voice": voice, "embedded": vector is not None, "fusion": old.suppress, "fusion_reason": old.reason, "fusion_at_start": at_start.suppress,
        "new": d.is_echo, "reason": d.reason, "ms": ms, "human_got": round(got, 3)}


def interval(hits, lines):
    """95%, resampling whole script lines because one line appears in several conditions."""
    hits, lines = np.asarray(hits, float), np.asarray(lines)
    names = np.unique(lines)
    if hits.mean() in (0.0, 1.0):
        edge = 1 - 0.025 ** (1 / names.size)
        return (0.0, edge) if hits.mean() == 0 else (1 - edge, 1.0)
    sums = np.array([hits[lines == n].sum() for n in names])
    sizes = np.array([(lines == n).sum() for n in names])
    pick = np.random.default_rng(0).integers(names.size, size=(4000, names.size))
    return tuple(np.percentile(sums[pick].sum(1) / sizes[pick].sum(1), [2.5, 97.5]))


def score():
    import multiprocessing as mp

    from core.components.transcription.cohere.speaker import CamPlusEmbedder

    heard = {r["key"]: r["text"] for r in map(json.loads, open(OUT / "asr.jsonl"))}
    embedder = CamPlusEmbedder()
    enrolled = {f"{e['voice']}|{e['lang']}": embedder.embed(read_wav(OUT / e["audio"])).tolist()
                for e in json.loads((OUT / "spoken.json").read_text()) if e["text"] in ENROL.values()}
    rows = [r for r in map(json.loads, open(OUT / "manifest.jsonl")) if recognizer_key(r) in heard]
    with mp.get_context("spawn").Pool(int(os.environ.get("M21_WORKERS", 3))) as workers:
        feats = workers.map(features, [(r, heard[recognizer_key(r)], enrolled) for r in rows], chunksize=8)
    with open(OUT / "features.jsonl", "w") as f:
        for r in feats:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(feats)} cases; load average {os.getloadavg()[0]:.0f}; ms per line p50/p95/max "
          f"{np.percentile([r['ms'] for r in feats], [50, 95, 100]).round(0)}")
    report()


def report():
    feats = [json.loads(l) for l in open(OUT / "features.jsonl")]
    empty = [r for r in feats if not r["letters"]]
    print("no words recognised, so no line:", {k: sum(r["kind"] == k for r in empty) for k in {r["kind"] for r in empty}})
    feats = [r for r in feats if r["letters"]]
    tune = [r for r in feats if r["split"] == "tune"]

    def pick(name):
        """Leaks least on scenes 1-2 while dropping at most 1% of plain human lines there."""
        human = [r[name] for r in tune if r["kind"] == "human"]
        return float(min(t for t in np.arange(0.05, 1.01, 0.01) if np.mean(np.array(human) >= t) <= 0.01))

    text_at, voice_at = pick("heard"), pick("voice")
    print(f"chosen on scenes 1-2: text >= {text_at:.2f}, voice >= {voice_at:.2f}")
    rules = {
        "text .60": lambda r: r["heard"] >= 0.6,
        "text tuned": lambda r: r["heard"] >= text_at,
        "voice .40": lambda r: r["voice"] >= 0.4,
        "voice tuned": lambda r: r["voice"] >= voice_at,
        "old fusion": lambda r: r["fusion"],
        "old fusion at line start": lambda r: r["fusion_at_start"],
        "audio": lambda r: r["audio"] >= 20,
        "audio+text": lambda r: r["audio"] >= 20 and r["heard"] >= 0.6,
        "audio+stretch": lambda r: r["audio"] >= 20 and r["stretch"] >= 0.5,
        "audio+cover": lambda r: r["audio"] >= 20 and r["covered"] >= 0.55,
        "all three": lambda r: r["new"],
    }
    groups = {
        "echo, all": lambda r: r["kind"] == "echo",
        **{f"echo {p}": (lambda r, p=p: r["kind"] == "echo" and r["info"]["path"] == p) for p in ("phone", "phone_noise", "across_room", "canceller")},
        **{f"echo SNR {n}": (lambda r, n=n: r["kind"] == "echo" and r["info"]["snr"] == n) for n in (0, 5, 15)},
        **{f"echo voice {v}": (lambda r, v=v: r["kind"] == "echo" and r["info"]["voice"] == v) for v in ("preset", "matched", "clone")},
        **{f"echo {v}": (lambda r, v=v: r["kind"] == "echo" and r["info"]["part"] == v) for v in ("whole", "head", "tail", "two")},
        **{f"echo {v}": (lambda r, v=v: r["kind"] == "echo" and r["info"]["lang"] == v) for v in ("en", "ko")},
        "human, all": lambda r: r["kind"] == "human",
        **{f"human {v}": (lambda r, v=v: r["kind"] == "human" and r["info"]["loudness"] == v) for v in ("natural", "quiet")},
        **{f"human {v}": (lambda r, v=v: r["kind"] == "human" and r["info"]["context"] == v) for v in ("unrelated", "same_words_preset", "same_words_matched", "same_words_clone")},
        **{f"double echo {v:+d} dB": (lambda r, v=v: r["kind"] == "double" and r["info"]["ehr"] == v) for v in (-10, 0, 10)},
        "double, person's words recognised": lambda r: r["kind"] == "double" and r["human_got"] >= 0.3,
        "tail_then_human": lambda r: r["kind"] == "tail_then_human",
        "echo_then_repeat": lambda r: r["kind"] == "echo_then_repeat",
        "along (same words, same time)": lambda r: r["kind"] == "along",
    }
    out = {}
    for split in ("test", "tune"):
        print(f"\n{split}: share of lines DROPPED [95%]")
        for name, member in groups.items():
            rows = [r for r in feats if r["split"] == split and member(r)]
            if not rows:
                continue
            cells = {}
            for rule, drop in rules.items():
                hits = [bool(drop(r)) for r in rows]
                low, high = interval(hits, [r["line"] for r in rows])
                cells[rule] = (sum(hits), round(100 * float(low), 1), round(100 * float(high), 1))
            out[f"{split}/{name}"] = {"cases": len(rows), "lines": len({r["line"] for r in rows}), **cells}
            print(f"{name:36s} n={len(rows):4d}/{len({r['line'] for r in rows})} " + " | ".join(f"{k} {100 * c[0] / len(rows):.1f} [{c[1]},{c[2]}]" for k, c in cells.items()))
    (OUT / "report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"build": build, "asr": asr, "score": score, "report": report}[sys.argv[1]]()
