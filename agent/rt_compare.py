"""Delay, quality and lines spoken early of live-speed runs. usage: python agent/rt_compare.py RUN [RUN ...]"""
import json
import statistics as st
import sys


def flat(d):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v)
        else:
            yield k, v


print(f"{'':44s}   wer   comet  lang  delay  +computing  drafts  confirm lag  mt median  mt worst  silent")
for run in sys.argv[1:]:
    m = {}
    for k, v in flat(json.load(open(f"{run}/summary.json"))["metrics"]):
        m.setdefault(k, v)
    r = [x for i in map(json.loads, open(f"{run}/items.jsonl")) for x in i["records"]]
    heard = [x for x in r if x["type"] == "transcribed"]
    said = [x for x in r if x["type"] == "translated"]
    lag = st.mean(x["committed_elapsed_sec"] - x["decision_audio_sec"] for x in heard)
    mt = [x["translated_elapsed_sec"] - x["committed_elapsed_sec"] for x in said if x["translated_elapsed_sec"] and x["committed_elapsed_sec"] and x["language"] != x["target_lang"]]
    print(f"{run.split('/')[-1]:44s} {m['wer']:.4f} {m['comet']:.4f} {m['lang_detect_accuracy']:.3f} {m['longyaal_ms']:6.0f} {m['longyaal_ca_ms']:9.0f} "
          f"{sum(x['commit_reason'] == 'lcp' for x in said):8d} {lag:11.3f} {st.median(mt):10.2f} {max(mt):9.2f} {sum(bool(x['original']) and not x['translation'] for x in said):6d}")
