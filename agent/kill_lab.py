"""A dev scene through the real transcriber, with and without its worker process being killed on the way (no translator).
Kills only the worker that this script started. usage: uv run --project bench python agent/kill_lab.py PIPELINE.yml WAV KILL_AT_SEC [KILL_AT_SEC ...]"""
import asyncio
import difflib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench import config  # noqa: E402
from core.components.transcription.cohere import transcriber as cohere  # noqa: E402
from core.pipeline import build  # noqa: E402
from core.utils import audio, stream  # noqa: E402

SR = 16000
AUDIO_SEC = 50
started = []


class Tracked(cohere.ManagedProcess):
    async def start(self):
        await super().start()
        started.append(self)


cohere.ManagedProcess = Tracked


def worker_pids(pid):
    out = [pid]
    for child in subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split():
        out += worker_pids(int(child))
    return out


async def main():
    spec = yaml.safe_load(open(sys.argv[1]))
    spec["pipeline"].pop("translation")
    dataset = (ROOT / "configs/datasets/northstar_ko+en-en_devlong.yml").read_text()
    cfg = config.from_text(Path(sys.argv[1]).stem, yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), "northstar_ko+en-en_devlong", dataset)
    pipeline = build(cfg)
    await pipeline.load()
    assert started, "a worker was already running: not mine to kill"
    x = sf.read(sys.argv[2], dtype="float32")[0][: AUDIO_SEC * SR]
    pcm, step = audio.to_pcm_bytes(np.concatenate([x, np.zeros(2 * SR, np.float32)])), SR // 5 * 2
    results = []
    for kills in ([], [float(a) for a in sys.argv[3:]]):
        stream.start_clock()
        pipeline.start(languages=["ko", "en"], target_lang="en", own_lang=None)
        made, slowest = [], 0.0
        for i in range(0, len(pcm), step):
            if kills and i / 2 / SR >= kills[0]:
                kills.pop(0)
                for pid in reversed(worker_pids(started[-1].process.pid)):
                    os.kill(pid, signal.SIGKILL)
                await started[-1].process.wait()
            stream.audio_position((i + step) / 2 / SR)
            began = time.monotonic()
            made += await pipeline.listen(pcm[i : i + step])
            slowest = max(slowest, time.monotonic() - began)
        made += await pipeline.finish()
        stream.stop_clock()
        lines = [y.original for y in made if y.type == "transcribed"]
        results.append(lines)
        print(f"lines {len(lines)} words {sum(len(t.split()) for t in lines)} slowest step {slowest:.1f} s, workers started {len(started)}", flush=True)
    print("\n".join(d for d in difflib.unified_diff(*results, "undisturbed", "killed", lineterm="", n=0)))
    await pipeline.close()


asyncio.run(main())
