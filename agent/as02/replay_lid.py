"""AS-02: replay the worker stream on item spans with and without language choice, logging each step.

usage (Cohere env):
  uv run --project core/components/transcription/cohere python agent/as02/replay_lid.py RUN_DIR \
      --ids ns_001,ns_034 --langs ko,en
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core/components/transcription/cohere"))
sys.path.insert(0, str(ROOT / "agent"))
import worker  # noqa: E402
from offline_cohere import CHUNK, POLICY, SR, TRAILING, load_span  # noqa: E402


class Logged(worker.LocalAgreementStream):
    def _step(self, t, last):
        n = len(self.final)
        super()._step(t, last)
        print(f"  t={t / SR:5.1f} lang={self.lang} final+={[u[0] for u in self.final[n:]]} partial={[u[0] for u in self.partial]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--langs", default="ko,en")
    a = ap.parse_args()
    ids = a.ids.split(",")
    rows = {json.loads(l)["id"]: json.loads(l) for l in (Path(a.run) / "items.jsonl").read_text().splitlines() if l.strip()}
    model = worker.CohereModel("CohereLabs/cohere-transcribe-2.0-nano", None)
    for i in ids:
        r = rows[i]
        audio = np.concatenate([load_span(r["audio"], r["offset"], r["duration_sec"]), np.zeros(TRAILING, np.float32)])
        for languages in (None, a.langs.split(",")):
            print(i, r["src_lang"], "languages", languages)
            s = Logged(model, None, languages=languages, **POLICY)
            for k in range(0, len(audio), CHUNK):
                s.feed(audio[k : k + CHUNK])
            s.close()
            print("  =>", s.final_text())


if __name__ == "__main__":
    main()
