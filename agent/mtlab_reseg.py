"""How much COMET the longform re-alignment alone costs: reference-transcript translations fed back as one stream."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mt_lab import ROOT, read, write
from bench.metrics.translation import translation_sentences

for run, target in (("1222-032059-DSREV-PFX-v3_devlong-fast", "en"), ("1222-035518-DSREV-PFX-v3_ko_devlong-fast", "ko")):
    given = read(ROOT / "agent/mtlab/ref-base" / run / "comet_inputs.jsonl")
    at, rows = 0, []
    for row in read(ROOT / "agent/runs" / run / "items.jsonl"):
        n = len(translation_sentences([row], target))
        if not n:
            continue
        row = copy.deepcopy(row)
        last = [r for r in row["records"] if r.get("translation") is not None][-1]
        row["records"] = [{**last, "translation": s["mt"], "original": s["src"], "target_lang": target}
                          for s in given[at:at + n]]
        at += n
        rows.append(row)
    write(ROOT / "agent/mtlab/ref-reseg" / run / "comet_inputs.jsonl", translation_sentences(rows, target))
    print(run, at, len(given))
