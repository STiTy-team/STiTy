"""Causal denoiser outputs of whole northstar-chaos sessions, aligned to the input. CPU only.
usage: uv run --project bench python agent/front_make.py OUT_DIR"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "agent")]
from front_lab_dsp import SR, level, read_wav  # noqa: E402

DATA = ROOT.parent / "datasets/northstar-chaos"
MODELS = Path.home() / ".cache/stity_models"
OUT = Path(sys.argv[1])


def denoiser(name):
    import sherpa_onnx as so
    part = ({"gtcrn": so.OfflineSpeechDenoiserGtcrnModelConfig(model=str(MODELS / "gtcrn_simple.onnx"))} if name == "gtcrn"
            else {"dpdfnet": so.OfflineSpeechDenoiserDpdfNetModelConfig(model=str(MODELS / f"{name}.onnx"))})
    return so.OnlineSpeechDenoiser(so.OnlineSpeechDenoiserConfig(model=so.OfflineSpeechDenoiserModelConfig(**part, num_threads=1)))


def run(name, x):
    d, out = denoiser(name), []
    pad = np.concatenate([x, np.zeros(SR, np.float32)])
    for i in range(0, len(pad), 3200):
        out.append(np.asarray(d.run(pad[i:i + 3200], SR).samples, np.float32))
    y = np.concatenate(out)
    n = min(len(x), len(y), 40 * SR)
    lags = range(0, 1600, 8)
    a = x[:n - 1600]
    lag = max(lags, key=lambda k: float(a @ y[k:k + len(a)]))
    y = y[lag:lag + len(x)]
    return np.pad(y, (0, len(x) - len(y))), lag


def job(args):
    group, name = args
    x = read_wav(DATA / f"audio/{group}.wav")
    t = time.time()
    source = level(x, run("dpdfnet2", x)[0]) if name.startswith("boosted_") else x
    y, lag = run(name.removeprefix("boosted_"), source)
    np.save(OUT / f"{group}.{name}.npy", y.astype(np.float16))
    return group, name, lag, round((time.time() - t) / (len(x) / SR), 3)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    groups = sorted({json.loads(l)["group"] for l in open(DATA / "manifest.jsonl")})
    with ProcessPoolExecutor(12) as pool:
        for r in pool.map(job, [(g, n) for n in ("dpdfnet8", "dpdfnet2", "gtcrn", "boosted_dpdfnet8") for g in groups]):
            print(*r, flush=True)
