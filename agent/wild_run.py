"""Real street recordings through the live transcriber (no translator call): every commit with its score and the gates' verdict.
usage: uv run --project bench python agent/wild_run.py PIPELINE.yml AUDIO_DIR OUT.jsonl"""
import asyncio
import dataclasses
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
from core.pipeline.revise import MIN_WORDS_OUTSIDE_LOOP, outside_loops  # noqa: E402
from core.utils import audio, stream  # noqa: E402
from core.utils.turns import word_count  # noqa: E402

SR = 16000


async def main():
    spec = yaml.safe_load(open(sys.argv[1]))
    spec["pipeline"].pop("translation")
    dataset = (ROOT / "configs/datasets/northstar_ko+en-en_devlong.yml").read_text()
    cfg = config.from_text(Path(sys.argv[1]).stem, yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), "northstar_ko+en-en_devlong", dataset)
    pipeline = build(cfg)
    await pipeline.load()
    judge, inside = pipeline._translate_one, False

    async def verdict(item, **state):
        nonlocal inside
        if inside:
            return await judge(item, **state)
        rest = outside_loops(item.original)
        kept = rest if word_count(rest) >= MIN_WORDS_OUTSIDE_LOOP else item.original
        doubtful = pipeline._is_doubtful(kept, item.confidence, state["context"])
        verdicts.append(bool(doubtful or pipeline._is_unproven(dataclasses.replace(item, original=kept), state["met_languages"])))
        inside = True
        try:
            return await judge(item, **state)
        finally:
            inside = False

    pipeline._translate_one = verdict
    with open(sys.argv[3], "w") as out:
        for path in sorted(Path(sys.argv[2]).glob("*.wav")):
            x, step = sf.read(path, dtype="float32")[0], SR // 5
            x = np.concatenate([x, np.zeros(4 * SR, np.float32)])
            pcm, made, verdicts = audio.to_pcm_bytes(x), [], []
            stream.start_clock()
            pipeline.start(languages=["ko", "en"], target_lang="en", own_lang=None)
            for i in range(0, len(pcm), step * 2):
                stream.audio_position((i + step * 2) / 2 / SR)
                made += await pipeline.listen(pcm[i:i + step * 2])
            made += await pipeline.finish()
            stream.stop_clock()
            heard = [y for y in made if y.type == "transcribed"]
            assert len(heard) == len(verdicts), (len(heard), len(verdicts))
            for y, held in zip(heard, verdicts):
                out.write(json.dumps({"id": path.stem, "at": y.decision_audio_sec, "lang": y.language, "conf": y.confidence, "held": held, "text": y.original}, ensure_ascii=False) + "\n")
            out.flush()
            print(path.stem, len(heard), "lines,", sum(verdicts), "held", flush=True)
    await pipeline.close()


asyncio.run(main())
