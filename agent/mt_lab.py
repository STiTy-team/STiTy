"""Offline translation lab on dev runs: fixed ASR commits (or reference transcripts), swappable translator.

usage (bench env): uv run --project bench python agent/mt_lab.py translate --run RUN_DIR --target en \
    --source asr|ref --name NAME [--set key=json ...] [--budget-usd 5]
  writes agent/mtlab/<name>/<run>/{units.jsonl,comet_inputs.jsonl}; per-call usage goes to translation_usage.jsonl
usage (comet env): uv run --project bench/metrics/comet python agent/mt_lab.py score DIR [DIR ...]
usage (any): python agent/mt_lab.py compare BASE_DIR CAND_DIR
"""
import argparse
import asyncio
import copy
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MAINLINE = ROOT / "configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit.yml"
SPENT = 0.613
NBEST_NOTE = ("The recognizer's other hypotheses for the same audio are listed after the line. Where they differ, use the "
              "conversation to decide what was really said, then translate only that. Never mention the alternatives.")


GLOSSARY_ASK = ("A live Korean-English interpreter is about to work in this setting: {scene}\nList the 60 words and expressions "
                "most likely to come up that speech recognition tends to mishear (dishes, drinks, job titles used as address, slang, "
                "business and product terms). One per line as: Korean = English. No other text.")
GLOSSARY_NOTE = ("Session glossary. If a word in the line sounds like a Korean glossary entry and that entry fits the sentence, "
                 "take it as that entry; otherwise ignore the glossary.")
NOTES = {
    "repair": ("When a word does not fit the conversation or is not a real word, assume it was misheard: work out which "
               "similar-sounding word the speaker must have said and translate that word. Never translate a misheard word "
               "literally, and never mention the correction."),
    "question": ("The recognizer's punctuation is unreliable. Decide from the wording and the conversation whether the line is a "
                 "question, and who it is about: in Korean the omitted subject of a question is usually the listener ('you')."),
}


def read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def build(registry, kind, settings):
    cls = registry.get(kind)
    return cls(cls.validate(settings, kind="translation"), cfg=None)


async def translate(args):
    import yaml
    from core.components.translation import translators
    from core.utils import env
    env.load()
    from bench.metrics.translation import translation_sentences

    total = sum(float(u.get("cost") or 0) for u in read(ROOT / "translation_usage.jsonl"))
    if total - SPENT >= args.budget_usd:
        sys.exit(f"budget used: {total - SPENT:.3f}")
    settings = yaml.safe_load(MAINLINE.read_text())["pipeline"]["translation"]
    kind = settings.pop("name")
    for item in args.set:
        key, value = item.split("=", 1)
        settings[key] = json.loads(value)
    kind = settings.pop("kind", kind)
    translator = build(translators, kind, settings)
    await translator.load()
    if args.glossary:
        terms = await translator._ask([{"role": "user", "content": GLOSSARY_ASK.format(scene=args.glossary)}])
        print("GLOSSARY " + " / ".join(terms.splitlines()))
        with_terms = translator._system_prompt
        translator._system_prompt = lambda base, **kw: with_terms(base, **kw) + " " + GLOSSARY_NOTE + "\n" + terms
    if args.note:
        base_prompt = translator._system_prompt
        translator._system_prompt = lambda base, **kw: base_prompt(base, **kw) + " " + NOTES[args.note]
    gate = asyncio.Semaphore(args.parallel)

    async def one(text, source, context):
        async with gate:
            return (await translator.translate(text, args.target, source, context=context))[0]

    run = Path(args.run)
    out = ROOT / "agent/mtlab" / args.name / run.name
    units = []
    if args.source.startswith("lab:"):
        key = args.source[4:]
        decoded = [r for r in read(ROOT / "agent/asrlab" / ("ns.jsonl" if "ns_" in run.name else "v3.jsonl")) if r["lang"] != args.target]
        sentences = read(run / "comet_inputs.jsonl")
        assert len(decoded) == len(sentences), (len(decoded), len(sentences))
        first = [r["verbatim-b5"] if key.startswith("nbest") else r[key] for r in decoded]
        if key.startswith("nbest"):
            plain = translator._prompt

            def with_alternatives(text, target, source, context, *, prefix=""):
                messages = plain(text, target, source, context, prefix=prefix)
                others = alternatives.get(text, [])
                if others:
                    messages[0]["content"] += " " + NBEST_NOTE
                    messages[1]["content"] += "\n\nOther ways the recognizer heard this line:\n" + "\n".join(f"- {o}" for o in others)
                return messages

            alternatives = {r["verbatim-b5"]: [h for h in dict.fromkeys(r["nbest"][1:]) if h and h != r["verbatim-b5"]] for r in decoded}
            translator._prompt = with_alternatives
        jobs = [one(t, r["lang"], [c for c in first[max(0, i - 6):i] if c]) for i, (t, r) in enumerate(zip(first, decoded))]
        for s, t, mt in zip(sentences, first, await asyncio.gather(*jobs)):
            units.append({"src": t, "mt": mt})
            s["mt"] = mt
    elif args.source == "ref":
        sentences = read(run / "comet_inputs.jsonl")
        jobs = [one(s["src"], s["pair"].split("-")[0], [p["src"] for p in sentences[max(0, i - 6):i]])
                for i, s in enumerate(sentences)]
        for s, mt in zip(sentences, await asyncio.gather(*jobs)):
            units.append({"src": s["src"], "mt": mt})
            s["mt"] = mt
    else:
        rows = copy.deepcopy(read(run / "items.jsonl"))
        jobs, slots = [], []
        for row in rows:
            row["records"] = [r for r in row["records"] if r.get("commit_reason") != "lcp"]
            said = []
            for r in row["records"]:
                if r.get("translation") is None or not r.get("original"):
                    continue
                if r.get("language") != args.target:
                    jobs.append(one(r["original"], r.get("language") or None, list(said)))
                    slots.append(r)
                said.append(r["original"])
        for r, mt in zip(slots, await asyncio.gather(*jobs)):
            r["translation"] = mt
            units.append({"src": r["original"], "mt": mt})
        sentences = translation_sentences(rows, args.target)
    write(out / "units.jsonl", units)
    write(out / "comet_inputs.jsonl", sentences)
    print(json.dumps({"out": str(out.relative_to(ROOT)), "units": len(units), "sentences": len(sentences),
                      "failed": translator.failed, "cost_usd": round(translator.cost_usd, 4),
                      "budget_used_usd": round(total - SPENT + translator.cost_usd, 4)}))
    await translator.close()


def score(args):
    from bench.metrics.comet.__main__ import sentence_scores
    todo = [Path(d) for d in args.dirs if not (Path(d) / "comet_scores.jsonl").exists()]
    loaded = [read(d / "comet_inputs.jsonl") for d in todo]
    flat = sentence_scores([s for rows in loaded for s in rows]) if todo else []
    at = 0
    for d, rows in zip(todo, loaded):
        write(d / "comet_scores.jsonl",
              [{"pair": r["pair"], "comet": v} for r, v in zip(rows, flat[at:at + len(rows)])])
        at += len(rows)
    for d in args.dirs:
        s = [r["comet"] for r in read(Path(d) / "comet_scores.jsonl")]
        print(f"{sum(s) / len(s):.4f} n={len(s)} {d}")


def compare(args):
    a, b = (read(Path(d) / "comet_inputs.jsonl") for d in (args.base, args.cand))
    x, y = ([r["comet"] for r in read(Path(d) / "comet_scores.jsonl")] for d in (args.base, args.cand))
    assert [s["src"] for s in a] == [s["src"] for s in b], "runs are not paired"
    delta = [q - p for p, q in zip(x, y)]
    rng = random.Random(0)
    boot = sorted(sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(2000))
    print(f"{sum(delta) / len(delta):+.4f} [{boot[50]:+.4f}, {boot[1949]:+.4f}] n={len(delta)}")
    for i in sorted(range(len(delta)), key=lambda i: delta[i])[:args.show] + \
            sorted(range(len(delta)), key=lambda i: -delta[i])[:args.show]:
        print(f"\n{delta[i]:+.3f}\n SRC  {a[i]['src']}\n REF  {a[i]['ref']}\n BASE {a[i]['mt']}\n CAND {b[i]['mt']}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
t = sub.add_parser("translate")
t.add_argument("--run", required=True)
t.add_argument("--target", required=True)
t.add_argument("--source", default="asr", help="asr | ref | lab:<key>")
t.add_argument("--name", required=True)
t.add_argument("--set", action="append", default=[])
t.add_argument("--glossary", help="one-line description of the setting, as a user would type it at session start")
t.add_argument("--note", choices=sorted(NOTES))
t.add_argument("--parallel", type=int, default=12)
t.add_argument("--budget-usd", type=float, default=5.0)
s = sub.add_parser("score")
s.add_argument("dirs", nargs="+")
c = sub.add_parser("compare")
c.add_argument("base")
c.add_argument("cand")
c.add_argument("--show", type=int, default=0)
if __name__ == "__main__":
    args = ap.parse_args()
    if args.cmd == "translate":
        asyncio.run(translate(args))
    else:
        {"score": score, "compare": compare}[args.cmd](args)
