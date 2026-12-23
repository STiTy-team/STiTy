"""Background voices after a conversation: every commit with its score and its loudness against the talkers.
Transcriber side only (no translator call). usage: uv run --project bench python agent/background_lab.py PIPELINE.yml OUT.jsonl"""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench import config  # noqa: E402
from core.pipeline import build  # noqa: E402
from core.utils import audio, stream  # noqa: E402

SR = 16000
D = ROOT.parent / "datasets"
read = lambda path, start, seconds: sf.read(path, start=int(start * SR), frames=int(seconds * SR), dtype="float32")[0]
level = lambda x, db: (x * 10 ** (db / 20) / np.sqrt(np.mean(x ** 2))).astype(np.float32)


async def main():
    spec = yaml.safe_load(open(sys.argv[1]))
    spec["pipeline"].pop("translation")
    dataset = (ROOT / "configs/datasets/northstar_ko+en-en_devlong.yml").read_text()
    cfg = config.from_text(Path(sys.argv[1]).stem, yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), "northstar_ko+en-en_devlong", dataset)
    pipeline = build(cfg)
    await pipeline.load()
    cafe = D / "augment/noise/cafe/demand_scafe_ch01.wav"
    with open(sys.argv[2], "w") as out:
        for group, start, noise_db in (("calm00", 0, -36), ("calm06", 150, -36), ("calm00", 0, -31), ("calm06", 150, -31)):
            talk = read(D / f"northstar-chaos/audio/{group}.wav", 0, 25)
            noise = level(read(cafe, start, 145), noise_db)
            x = np.concatenate([talk + noise[: len(talk)], noise[len(talk):]])
            db = 10 * np.log10(np.mean(x[: len(x) // 1600 * 1600].reshape(-1, 1600) ** 2, 1) + 1e-10)
            stream.start_clock()
            pipeline.start(languages=["ko", "en"], target_lang="en", own_lang=None)
            pcm, step, made = audio.to_pcm_bytes(x), SR // 5 * 2, []
            for i in range(0, len(pcm), step):
                stream.audio_position((i + step) / 2 / SR)
                made += await pipeline.listen(pcm[i:i + step])
            made += await pipeline.finish()
            stream.stop_clock()
            talkers = np.percentile(db[:250], 90)
            for y in made:
                if y.type == "transcribed":
                    at = y.decision_audio_sec
                    span = db[max(0, int(at * 10) - 80):int(at * 10)]
                    out.write(json.dumps({"scene": f"{group} cafe {noise_db}", "at": at, "background": at > 29, "lang": y.language, "conf": y.confidence,
                                          "under_talkers_db": round(float(talkers - np.percentile(span, 90)), 1), "text": y.original}, ensure_ascii=False) + "\n")
                    out.flush()
    await pipeline.close()


asyncio.run(main())
