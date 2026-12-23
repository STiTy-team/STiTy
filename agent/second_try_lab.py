"""Network only: the same line with and without a backup request, from one trial (the first request always finishes).
usage (bench env, code of agent/x/SECOND-TRY on PYTHONPATH): python agent/second_try_lab.py RUN LINES LIMIT_SEC"""
import asyncio
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
from core.components.translation import translators  # noqa: E402
from core.utils import env  # noqa: E402

run, count, limit = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
config = next((ROOT / "configs/pipelines").glob("*fm4_sguard_beam2_reg_revise_async_commit.yml"))


async def main():
    env.load(ROOT / ".env") if env.load.__code__.co_argcount else env.load()
    settings = yaml.safe_load(config.read_text())["pipeline"]["translation"]
    cls = translators.get(settings.pop("name"))
    tr = cls(cls.validate(settings, kind="translation"), cfg=None)
    await tr.load()
    tr.usage_path = ROOT / "translation_usage.jsonl"
    lines = [r["original"] for i in map(json.loads, open(run / "items.jsonl")) for r in i["records"] if r["type"] == "transcribed" and r.get("language") == "ko"]
    lines = (lines * (count // len(lines) + 1))[:count]
    gate, rows = asyncio.Semaphore(5), []

    async def ask(messages):
        start = time.monotonic()
        await tr._chat(messages, tr.model, allow_empty=True)
        return time.monotonic() - start

    async def one(text):
        async with gate:
            messages = tr._prompt(text, "en", "ko", [])
            first = asyncio.create_task(ask(messages))
            done, _ = await asyncio.wait({first}, timeout=limit)
            second = None if done else await ask(messages)
            rows.append((await first, second))

    results = await asyncio.gather(*(one(t) for t in lines), return_exceptions=True)
    print("failed", sum(isinstance(r, Exception) for r in results), next((repr(r) for r in results if isinstance(r, Exception)), ""))
    plain = sorted(a for a, _ in rows)
    backed = sorted(a if b is None else min(a, limit + b) for a, b in rows)
    n = len(rows)
    for name, v in (("plain", plain), ("backup", backed)):
        print(name, f"n={n} mean {sum(v) / n:.3f} median {v[n // 2]:.2f} 95% {v[int(.95 * n)]:.2f} 99% {v[int(.99 * n)]:.2f} worst", [round(x, 2) for x in v[-5:]])
    twice = [(round(a, 2), round(limit + b, 2)) for a, b in rows if b is not None]
    print(f"asked twice {len(twice)} ({100 * len(twice) / n:.1f}%), second won {sum(b < a for a, b in twice)}", sorted(twice)[-12:])
    await tr.close()


asyncio.run(main())
