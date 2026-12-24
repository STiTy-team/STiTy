"""Do translations still arrive, and how late, when the first provider in the order refuses requests? Dev lines only, network only.
usage (bench env): PYTHONPATH=. python agent/outage_lab.py RUN LINES"""
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
from core.components.translation import translators  # noqa: E402
from core.utils import env  # noqa: E402

run, count = Path(sys.argv[1]), int(sys.argv[2])
config = next((ROOT / "configs/pipelines").glob("*reg_revise_open*_prov_hop05a3.yml"))
STEADY = ["inference-net/fp8", "cohere/fp8"]
ORDERS = {"steady first": STEADY, "refusing provider first": ["baseten", *STEADY], "unknown provider first": ["no-such-provider", *STEADY]}


async def main():
    env.load(ROOT / ".env") if env.load.__code__.co_argcount else env.load()
    settings = yaml.safe_load(config.read_text())["pipeline"]["translation"]
    cls = translators.get(settings.pop("name"))
    tr = cls(cls.validate(settings, kind="translation"), cfg=None)
    await tr.load()
    tr.usage_path = ROOT / "translation_usage.jsonl"
    lines = [r["original"] for i in map(json.loads, open(run / "items.jsonl")) for r in i["records"] if r["type"] == "transcribed" and r.get("language") == "ko"][:count]
    gate, who = asyncio.Semaphore(8), []
    record = tr._record_usage
    tr._record_usage = lambda data, *rest: (who.append(data.get("provider")), record(data, *rest))

    async def one(text):
        async with gate:
            start = time.monotonic()
            said, _ = await tr.translate(text, "en", "ko", [])
            return bool(said), time.monotonic() - start

    for name, order in ORDERS.items():
        tr.extra_body = {**tr.extra_body, "provider": {"order": order, "allow_fallbacks": True}}
        who.clear()
        got = await asyncio.gather(*(one(t) for t in lines))
        sec = sorted(s for _, s in got)
        print(f"{name:26} translated {sum(ok for ok, _ in got)}/{len(got)} sec median {sec[len(sec) // 2]:.2f} 95% {sec[int(.95 * len(sec))]:.2f} worst {sec[-1]:.2f}", Counter(who).most_common(5), flush=True)
    print(f"cost ${tr.cost_usd:.4f}")
    await tr.close()


asyncio.run(main())
