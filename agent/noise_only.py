"""What the pipeline says when nobody speaks: silence, hum, cafe at two levels, and a cafe after a real conversation.
usage: uv run --project bench python agent/noise_only.py PIPELINE.yml OUT.json   (uses the .env key; calls log their usage)"""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench import config  # noqa: E402
from core.pipeline import build  # noqa: E402
from core.utils import audio, env, stream  # noqa: E402

SR = 16000
D = ROOT.parent / "datasets"
rng = np.random.default_rng(0)


def at_level(x, db):
    return (x * 10 ** (db / 20) / np.sqrt(np.mean(x ** 2))).astype(np.float32)


def cafe(start, seconds, channel="01"):
    return sf.read(D / f"augment/noise/cafe/demand_scafe_ch{channel}.wav", start=start * SR, frames=seconds * SR, dtype="float32")[0]


def hum(seconds):
    spectrum = np.fft.rfft(rng.standard_normal(seconds * SR))
    spectrum /= np.sqrt(np.maximum(np.fft.rfftfreq(seconds * SR, 1 / SR), 20))
    return np.fft.irfft(spectrum)


talk = sf.read(D / "northstar-chaos/audio/calm00.wav", frames=25 * SR, dtype="float32")[0]
SCENES = {
    "near silence": (at_level(rng.standard_normal(60 * SR), -75), 0),
    "steady hum": (at_level(hum(60), -40), 0),
    "cafe, quiet": (at_level(cafe(0, 90), -42), 0),
    "cafe, loud": (at_level(cafe(100, 90), -26), 0),
    "talk, then cafe": (np.concatenate([talk + at_level(cafe(200, 25), -36), at_level(cafe(225, 60), -36)]), 29),
}


async def main():
    env.load()
    text = Path(sys.argv[1]).read_text()
    dataset = (ROOT / "configs/datasets/northstar_ko+en-en_devlong.yml").read_text()
    cfg = config.from_text(Path(sys.argv[1]).stem, text, "northstar_ko+en-en_devlong", dataset)
    pipeline = build(cfg)
    await pipeline.load()
    result = {}
    for name, (x, ignore) in SCENES.items():
        stream.start_clock()
        pipeline.start(languages=["ko", "en"], target_lang="en", own_lang=None)
        pcm, lines, heard = audio.to_pcm_bytes(x), [], 0.0
        step = SR // 5 * 2
        for i in range(0, len(pcm), step):
            heard = (i + step) / 2 / SR
            stream.audio_position(heard)
            lines += [(heard, y) for y in await pipeline.listen(pcm[i:i + step])]
        lines += [(heard, y) for y in await pipeline.finish()]
        stream.stop_clock()
        made = [(round(at, 1), y.language, y.original, y.translation) for at, y in lines if y.type == "translated" and at > ignore]
        spoken = [m for m in made if m[3].strip()]
        minutes = len(x) / SR / 60 - ignore / 60
        result[name] = {"minutes": minutes, "spoken": spoken, "silenced": [m for m in made if not m[3].strip() and m[2].strip()]}
        print(f"{name:18s} spoken {len(spoken)} in {minutes:.1f} min, held back {len(result[name]['silenced'])}", flush=True)
        for m in spoken:
            print("    SPOKEN ", *m, flush=True)
        for m in result[name]["silenced"]:
            print("    held   ", *m[:3], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    await pipeline.close()


asyncio.run(main())
