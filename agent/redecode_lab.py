"""Decode every committed line of a run again without its live prefix, using only audio heard by the time it was committed.
usage: uv run --project core/components/transcription/cohere python agent/redecode_lab.py OUT RUN_DIR [RUN_DIR ...]"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "agent"), str(ROOT / "core/components/transcription/cohere")]
import worker  # noqa: E402
from offline_cohere import load_span  # noqa: E402

LEADS = {"lead1.5": 1.5, "lead10": 10.0}
m = worker.CohereModel("CohereLabs/cohere-transcribe-2.0", None)
with open(sys.argv[1], "w") as f, m.torch.no_grad():
    for run in map(Path, sys.argv[2:]):
        for item in map(json.loads, (run / "items.jsonl").open()):
            previous = 0.0
            for x in item["records"]:
                if x["type"] != "transcribed":
                    continue
                end = x["decision_audio_sec"]
                row = {"run": run.name, "id": item["id"], "end": end, "language": x["language"], "live": x["original"]}
                for name, lead in LEADS.items():
                    start = max(0.0, previous - lead, end - 30.0)
                    if end - start < 0.3:
                        row[name] = ""
                        continue
                    began = time.monotonic()
                    words, _, _ = m.hypothesis_in(load_span(item["audio"], start, end - start), [x["language"]], [], False, 0.0, 2)
                    row[name] = " ".join(w.strip() for w, _ in words)
                    row[name + "_sec"] = round(time.monotonic() - began, 3)
                previous = end
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            print(run.name, item["id"], flush=True)
