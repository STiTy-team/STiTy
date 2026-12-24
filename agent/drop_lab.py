"""Real translator with the network cut for the first seconds. usage (bench env): PYTHONPATH=. python agent/drop_lab.py CUT_SEC"""
import asyncio
import sys
import time
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
from core.components.translation import translators  # noqa: E402
from core.utils import env  # noqa: E402

cut = float(sys.argv[1])
LINES = ("에이 무슨 소리예요? 한국에서는 고기 먹고 나면 냉면으로 마무리해야 됩니다.", "물냉 비냉 중에 뭘로 하실래요?", "아, 됐어요. 다음에 사세요.")


class CutOff(httpx.AsyncHTTPTransport):
    async def handle_async_request(self, request):
        if time.monotonic() < until:
            raise httpx.ConnectError("Temporary failure in name resolution")
        return await super().handle_async_request(request)


async def main():
    global until
    env.load(ROOT / ".env") if env.load.__code__.co_argcount else env.load()
    settings = yaml.safe_load(next((ROOT / "configs/pipelines").glob("*reg_revise_open*_hop05a3.yml")).read_text())["pipeline"]["translation"]
    cls = translators.get(settings.pop("name"))
    for name, extra in (("before", {"keep_trying_sec": 0.0}), ("now", {})):
        tr = cls(cls.validate({**settings, **extra}, kind="translation"), cfg=None)
        await tr.load()
        tr.usage_path = ROOT / "translation_usage.jsonl"
        tr.client = httpx.AsyncClient(transport=CutOff(), headers=tr.client.headers, timeout=20.0)
        until = time.monotonic() + cut
        start = time.monotonic()
        got = await asyncio.gather(*(tr.translate(t, "en", "ko", []) for t in LINES))
        print(name, f"{time.monotonic() - start:.1f} s", [t for t, _ in got])
        await tr.close()


asyncio.run(main())
