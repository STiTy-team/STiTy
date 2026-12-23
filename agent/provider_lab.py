"""Does the wording of early translations depend on which provider OpenRouter picks? Dev lines only, network only.
For each route: the first 8 words of a line twice (same request), then its first 10 words (the next draft).
usage (bench env): PYTHONPATH=. python agent/provider_lab.py RUN LINES OUT"""
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
from core.components.translation import translators  # noqa: E402
from core.pipeline.revise import lcp_length  # noqa: E402
from core.utils import env  # noqa: E402

run, count, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
config = next((ROOT / "configs/pipelines").glob("*reg_revise_open*_try2_uend.yml"))
MAX_USD = 0.25


async def main():
    env.load(ROOT / ".env") if env.load.__code__.co_argcount else env.load()
    settings = yaml.safe_load(config.read_text())["pipeline"]["translation"]
    cls = translators.get(settings.pop("name"))
    tr = cls(cls.validate(settings, kind="translation"), cfg=None)
    await tr.load()
    tr.usage_path = ROOT / "translation_usage.jsonl"
    found = (await tr.client.get(f"{tr.url}/models/{tr.model}/endpoints")).json()["data"]["endpoints"]
    for e in found:
        print("endpoint", e.get("tag"), e.get("quantization"), "price in/out per M", *(round(float(e["pricing"][k]) * 1e6, 3) for k in ("prompt", "completion")), "seed" in (e.get("supported_parameters") or []), flush=True)
    routes = [None, *dict.fromkeys(e["tag"] for e in found)]
    lines = [r["original"].split() for i in map(json.loads, open(run / "items.jsonl")) for r in i["records"] if r["type"] == "transcribed" and r.get("language") == "ko"]
    lines = [w for w in lines if len(w) >= 11][:count]
    gate, rows = asyncio.Semaphore(4), []

    async def ask(route, text):
        if tr.cost_usd > MAX_USD:
            raise RuntimeError("cost limit")
        body = {"model": tr.model, "messages": tr._prompt(text, "en", "ko", []), "max_tokens": 256, **tr.extra_body}
        if route:
            body["provider"] = {"only": [route], "allow_fallbacks": False}
        start = time.monotonic()
        reply = await tr.client.post(f"{tr.url}/chat/completions", json=body)
        reply.raise_for_status()
        data = reply.json()
        tr._record_usage(data, tr.model, data["choices"][0].get("finish_reason"))
        return data["choices"][0]["message"].get("content") or "", data.get("provider"), time.monotonic() - start

    async def one(route, words):
        async with gate:
            try:
                got = [await ask(route, " ".join(words[:n])) for n in (8, 8, 10)]
            except Exception as e:  # noqa: BLE001
                rows.append({"route": route, "error": repr(e)[:160]})
                return
            rows.append({"route": route, "source": " ".join(words[:10]), "drafts": [g[0] for g in got], "providers": [g[1] for g in got], "sec": [g[2] for g in got]})

    for route in routes:
        await asyncio.gather(*(one(route, w) for w in lines))
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for route in routes:
        ok = [r for r in rows if r["route"] == route and "drafts" in r]
        bad = [r["error"] for r in rows if r["route"] == route and "error" in r]
        if not ok:
            print(f"{route or 'default':28} no answers", bad[:1])
            continue
        d = [[x.split() for x in r["drafts"]] for r in ok]
        same = sum(a == b for a, b, _ in d) / len(d)
        again = sum(lcp_length([a, b]) / max(1, len(a)) for a, b, _ in d) / len(d)
        grown = sum(lcp_length([b, c]) / max(1, len(b)) for _, b, c in d) / len(d)
        sec = sorted(s for r in ok for s in r["sec"])
        print(f"{route or 'default':28} n {len(ok)} failed {len(bad)} | same request, same words {same:.2f} shared start {again:.2f} | next draft shares start {grown:.2f} | sec median {sec[len(sec) // 2]:.2f} 95% {sec[int(.95 * len(sec))]:.2f} worst {sec[-1]:.2f}")
    print("default routing used", Counter(p for r in rows if r["route"] is None and "providers" in r for p in r["providers"]).most_common())
    print(f"cost ${tr.cost_usd:.4f} calls {tr.calls}")
    await tr.close()


asyncio.run(main())
