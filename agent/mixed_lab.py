"""Commits labelled with the target language that still hold words in another script, sent to the translator with the language open.
usage: uv run --project bench python agent/mixed_lab.py   (needs the .env keys; every call logs its usage)"""
import asyncio
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.components.translation import translators  # noqa: E402

LINES = ["영어로는 인풋 is king.", "아, I think I'll pass on anything that's still moving. Thanks.", "I, I, I, 무슨 말씀이세요?",
         "Okay, 어, 감사합니다, everyone.", "Wait, 이모? Is she your aunt?", "Hey, 궁금해요.", "Oh, 그럼요.",
         "Like when you go into a shop here, they say \"uh, 안녕하세요\" or like they welcome you."]
config = yaml.safe_load(open(next((ROOT / "configs/pipelines").glob("*revise_open_gate50_loopesc_gap15_newc25.yml"))))


async def main():
    options = dict(config["pipeline"]["translation"])
    kind = translators.get(options.pop("name"))
    t = kind(kind.validate(options, kind="translation"), cfg=None)
    await t.load()
    t.start(languages=["ko", "en"], target_lang="en")
    for line in LINES:
        out, heard = await t.translate(line, "en", None, context=[])
        print(f"{line}\n   -> {out}   [{heard}]")
    await t.close()


asyncio.run(main())
