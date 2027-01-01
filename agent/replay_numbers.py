"""Replay saved recognizer output through the server's translation processor, number check off and on.

Only lines that state a number are replayed, each with the two lines before it. Both passes share
STITY_MT_CACHE_PATH, so identical requests get identical replies.

    bench/.venv/bin/python agent/replay_numbers.py OUT.json {cloud|local} RUN_DIR...
"""

import asyncio
import dataclasses
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, ".")

from core.components.registry import Partial, Transcribed, Translated
from core.components.translation.number_check import check_numbers, stated
from core.pipeline.revising_processor import DEFAULTS, RevisingTranslationProcessor

CONFIG = "configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_prod_alpha_single_channel.yml"
AT_ONCE = 8
USAGE = Path(__file__).resolve().parent.parent / "translation_usage.jsonl"


def fields(kind, record):
    names = {f.name for f in dataclasses.fields(kind)}
    return kind(**{k: v for k, v in record.items() if k in names})


def pieces(run_dir, target):
    for row in map(json.loads, (Path(run_dir) / "items.jsonl").open()):
        lines, open_line = [], []
        for record in row["records"]:
            if record["type"] == "partial":
                raw = {**record, "translation": "", "committed_translation": "", "target_lang": ""}
                open_line.append(fields(Partial, raw))
            elif record["type"] == "transcribed":
                lines.append([*open_line, fields(Transcribed, record)])
                open_line = []
        wanted = [
            i for i, line in enumerate(lines)
            if line[-1].language != target and stated(line[-1].original)
        ]
        keep = sorted({j for i in wanted for j in range(max(0, i - 2), i + 1)})
        group = []
        for i in keep:
            if group and i != group[-1] + 1:
                yield row["id"], target, [lines[j] for j in group]
                group = []
            group.append(i)
        if group:
            yield row["id"], target, [lines[j] for j in group]


async def play(translator, settings, target, lines):
    calls = 0

    class Counted:
        degraded = False

        def start(self, **_):
            pass

        async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
            nonlocal calls
            calls += 1
            return await translator.translate(text, target_lang, source_lang, context=context, prefix=prefix)

    processor = RevisingTranslationProcessor({"translation": Counted()}, settings=settings)
    processor.start(languages=["ko", "en"], target_lang=target)
    out = []
    for line in lines:
        said = []
        for item in line:
            for got in await processor.process(item):
                if isinstance(got, Translated) and got.translation:
                    said.append([got.commit_reason, got.translation])
        out.append({"source": line[-1].original, "language": line[-1].language, "said": said})
    return out, calls


async def main(out_path, which, run_dirs):
    config = yaml.safe_load(open(CONFIG))["pipeline"]
    spec = config["translation"]
    if which == "cloud":
        from core.components.translation.api import ApiTranslation as Translator

        spec = {k: v for k, v in spec.items() if k not in ("name", "local_fallback", "stream_drafts")}
        spec["usage_path"] = str(USAGE)
    else:
        from core.components.translation.local import LocalTranslation as Translator

        names = ("model", "device", "quant", "context_turns", "max_new_tokens")
        spec = {k: spec["local_fallback"][k] for k in names}
    translator = Translator(spec, cfg=None)
    await translator.load()
    settings = {k: v for k, v in config.items() if k in DEFAULTS and k != "stream_drafts"}
    gate = asyncio.Semaphore(AT_ONCE if which == "cloud" else 1)
    jobs = [(d, *p) for d in run_dirs for target in ("en", "ko") for p in pieces(d, target)]
    print(f"{len(jobs)} pieces, {sum(len(j[3]) for j in jobs)} lines", flush=True)

    async def one(run_dir, item, target, lines):
        async with gate:
            off, off_calls = await play(translator, {**settings, "number_check": False}, target, lines)
            on, on_calls = await play(translator, {**settings, "number_check": True}, target, lines)
        return [
            {"run": run_dir, "item": item, "target": target, "off": a, "on": b} for a, b in zip(off, on)
        ], off_calls, on_calls

    done = await asyncio.gather(*[one(*job) for job in jobs])
    rows = [row for group, _, _ in done for row in group]
    Path(out_path).write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    def text(side):
        return " ".join(t for _, t in side["said"])

    foreign = [r for r in rows if r["off"]["language"] != r["target"]]
    lost = {
        side: sum(not check_numbers(r[side]["source"], text(r[side])).ok for r in foreign) for side in ("off", "on")
    }
    print(f"lines {len(foreign)} numbers lost {lost} calls off {sum(d[1] for d in done)} on {sum(d[2] for d in done)}")
    for r in foreign:
        if text(r["off"]) != text(r["on"]) or not check_numbers(r["on"]["source"], text(r["on"])).ok:
            print("-", r["item"], r["target"], "|", r["on"]["source"])
            print("   off", r["off"]["said"])
            print("   on ", r["on"]["said"])


asyncio.run(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
