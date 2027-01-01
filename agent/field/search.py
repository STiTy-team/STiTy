import json
import subprocess
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CC_ONLY = "EgIwAQ%253D%253D"
PER_QUERY = 15
HERE = Path(__file__).resolve().parent


def find(row):
    setting, query = row
    url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}&sp={CC_ONLY}"
    done = subprocess.run(["yt-dlp", "--flat-playlist", "--no-warnings", "--playlist-end", str(PER_QUERY), "-j", url],
                          capture_output=True, text=True, timeout=120)
    hits = [json.loads(line) for line in done.stdout.splitlines()]
    return [{"setting": setting, "query": query, "id": h["id"], "duration": h.get("duration"),
             "channel": h.get("channel"), "title": h.get("title"), "views": h.get("view_count")} for h in hits]


def main():
    rows = [line.split("\t") for line in (HERE / "queries.tsv").read_text().splitlines() if line.strip()]
    seen, out = set(), []
    with ThreadPoolExecutor(3) as pool:
        for hits in pool.map(find, rows):
            for h in hits:
                if h["id"] not in seen and 45 <= (h["duration"] or 0) <= 7200:
                    seen.add(h["id"])
                    out.append(h)
    Path(sys.argv[1]).write_text("".join(json.dumps(h, ensure_ascii=False) + "\n" for h in out))
    print(len(rows), "queries", len(out), "videos")


main()
