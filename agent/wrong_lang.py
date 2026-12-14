"""Count committed words written in a script that none of the configured languages uses (AS-02).

usage: python3 -I agent/wrong_lang.py RUN_DIR [--langs ko,en] [--ids file.json:key] [--json OUT]
       [--per-group OUT]   # {group: count} for paired.py (count per scene)

A word is "wrong script" when any of its letters belongs to a script that no configured language uses
(a ko+en run allows Hangul and Latin; Japanese kana or Chinese characters count, also inside "哟요"). Digits and
punctuation are neutral. Also counts, per commit, the language label against the item's own language
(item-level runs only: one language per item) and commits labelled with the target language that are
mostly in another configured language's script (those are passed through untranslated).
Configured languages default to the item source languages seen in the run.
"""
import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SCRIPTS = {
    "ko": {"HANGUL"}, "ja": {"HIRAGANA", "KATAKANA", "CJK"}, "zh": {"CJK"},
    "ar": {"ARABIC"}, "fa": {"ARABIC"}, "ur": {"ARABIC"}, "he": {"HEBREW"},
    "ru": {"CYRILLIC"}, "uk": {"CYRILLIC"}, "bg": {"CYRILLIC"}, "sr": {"CYRILLIC", "LATIN"},
    "el": {"GREEK"}, "hi": {"DEVANAGARI"}, "mr": {"DEVANAGARI"}, "bn": {"BENGALI"}, "th": {"THAI"},
    "ta": {"TAMIL"}, "te": {"TELUGU"}, "ka": {"GEORGIAN"}, "hy": {"ARMENIAN"}, "am": {"ETHIOPIC"},
}


def scripts_of(lang: str) -> set[str]:
    return SCRIPTS.get(lang, {"LATIN"})


def letter_scripts(word: str) -> set[str]:
    out = set()
    for ch in word:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            out.add(name.split()[0] if name else "?")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--langs")
    ap.add_argument("--ids")
    ap.add_argument("--json")
    ap.add_argument("--per-group")
    a = ap.parse_args()
    rows = [json.loads(l) for l in (Path(a.run) / "items.jsonl").read_text().splitlines() if l.strip()]
    if a.ids:
        path, key = a.ids.rsplit(":", 1)
        keep = set(json.loads(Path(path).read_text())[key])
        rows = [r for r in rows if r["id"] in keep]
    langs = a.langs.split(",") if a.langs else sorted({r["src_lang"] for r in rows if r.get("src_lang")})
    allowed = set().union(*(scripts_of(l) for l in langs))
    summary = json.loads((Path(a.run) / "summary.json").read_text())
    target = summary.get("dataset", {}).get("target") or summary.get("config", {}).get("target")
    words = wrong = commits = labelled = label_ok = passthrough = 0
    per_group, items, labels = defaultdict(int), [], Counter()
    for r in rows:
        group = r.get("group") or r["id"]
        per_group[group] += 0
        bad = []
        for rec in r.get("records", []):
            if rec.get("type") != "transcribed":
                continue
            commits += 1
            lang = rec.get("language") or ""
            if lang:
                labelled += 1
                labels[f"{r.get('src_lang')}->{lang}"] += 1
                label_ok += lang == r.get("src_lang")
            ws = rec["original"].split()
            words += len(ws)
            bad += [w for w in ws if letter_scripts(w) - allowed]
            if target and lang == target:
                own = scripts_of(target)
                other = sum(1 for w in ws if (s := letter_scripts(w)) and (s & allowed) and not (s & own))
                passthrough += other * 2 > len(ws)
        wrong += len(bad)
        per_group[group] += len(bad)
        if bad:
            items.append({"id": r["id"], "src_lang": r.get("src_lang"), "wrong": bad})
    out = {
        "run": a.run, "langs": langs, "words": words, "wrong_script_words": wrong,
        "wrong_script_items": len(items), "commits": commits, "labelled_commits": labelled,
        "label_accuracy": label_ok / labelled if labelled else None, "labels": dict(sorted(labels.items())),
        "target_label_other_script_commits": passthrough, "items": items,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, ensure_ascii=False))
    for it in items:
        print(" ", it["id"], it["src_lang"], " ".join(it["wrong"]))
    if a.json:
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    if a.per_group:
        Path(a.per_group).write_text(json.dumps(dict(per_group), indent=1))


if __name__ == "__main__":
    main()
