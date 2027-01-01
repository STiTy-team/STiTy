import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KEEP = ("id", "title", "channel", "channel_url", "uploader", "upload_date", "duration", "license", "age_limit",
        "availability", "language", "view_count", "description", "categories", "tags")


def details(video_id):
    done = subprocess.run(["yt-dlp", "-J", "--skip-download", "--no-warnings", "--sleep-requests", "0.5",
                           f"https://www.youtube.com/watch?v={video_id}"], capture_output=True, text=True, timeout=180)
    if done.returncode:
        return {"id": video_id, "error": done.stderr.strip()[-200:]}
    full = json.loads(done.stdout)
    row = {k: full.get(k) for k in KEEP}
    row["description"] = (row["description"] or "")[:600]
    row["human_subs"] = sorted(k for k in (full.get("subtitles") or {}) if k != "live_chat")
    row["spoken_auto"] = sorted(k for k in (full.get("automatic_captions") or {}) if k.endswith("-orig"))
    return row


def main():
    found, out = Path(sys.argv[1]), Path(sys.argv[2])
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    ids = [r["id"] for r in map(json.loads, found.read_text().splitlines()) if r["id"] not in done]
    with out.open("a") as f, ThreadPoolExecutor(4) as pool:
        for row in pool.map(details, ids):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


main()
