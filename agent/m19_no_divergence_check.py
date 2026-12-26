"""M19, found after the results were seen: the risk score without beam divergence, tested across sources and
leaving one recording out. This is a lead to check on new recordings, not a pass of the rule in m19_risk_vs_shipped.py.

usage: bench/.venv/bin/python agent/m19_no_divergence_check.py --logs <main checkout>/agent/logs
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m19_risk_vs_shipped as m19  # noqa: E402
from m19_risk_ablations import MODELS  # noqa: E402

COLS = MODELS["all but divergence"]


def one(args):
    or_shipped, train, test = args
    f = m19.fold(train, test, m19.run_arm(train, m19.SHIPPED), COLS, or_shipped)
    rules = m19.SHIPPED if or_shipped else {}
    return f["rows"], m19.run_arm(test, rules, COLS, f["model"], f["limit"], use_ready=True), f["limit"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, required=True)
    logs = ap.parse_args().logs
    ns, v3 = m19.load(logs / "trace_ns_bf16.jsonl"), m19.load(logs / "trace_v3_fp16.jsonl")
    both = ns + v3
    scenes = dict.fromkeys(u["scene"] for u in both)
    tests = {"ns->v3": [(ns, v3)], "v3->ns": [(v3, ns)],
             "leave one out": [([u for u in both if u["scene"] != s], [u for u in both if u["scene"] == s]) for s in scenes]}
    with ProcessPoolExecutor(10) as pool:
        for name, folds in tests.items():
            ref = [r for _, te in folds for r in m19.run_arm(te, m19.SHIPPED)]
            ref_ready = [r for _, te in folds for r in m19.run_arm(te, m19.SHIPPED, use_ready=True)]
            for or_shipped in (True, False):
                got = list(pool.map(one, [(or_shipped, *f) for f in folds]))
                rows, ready = [r for g in got for r in g[0]], [r for g in got for r in g[1]]
                print(name, "shipped or" if or_shipped else "alone", m19.summary(rows), [round(g[2], 3) for g in got])
                print("   vs shipped", m19.compare(rows, ref))
                print("   counting early speak", m19.compare(ready, ref_ready))
                for r in rows:
                    if r["wrong"] and "extra" in r["kinds"]:
                        print("     ", r["scene"], r["diff"], "|", r["early_text"], "->", r["final_text"][:140])


if __name__ == "__main__":
    main()
