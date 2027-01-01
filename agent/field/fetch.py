import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1])
PAUSE_SEC = 4
WALL = "not a bot"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    wall_hits = 0
    lines = (HERE / "shortlist.tsv").read_text().splitlines()
    for line in reversed(lines) if "--from-end" in sys.argv else lines:
        video_id = line.split("\t")[0]
        if (RAW / f"{video_id}.info.json").exists():
            continue
        done = subprocess.run(
            ["yt-dlp", "-q", "--no-warnings", "--no-playlist", "-f", "ba[format_note*=original]/ba", "--write-info-json",
             "--write-subs", "--sub-langs", "ko.*,en.*,ja.*,zh.*,es.*,fr.*,vi.*", "--sub-format", "vtt", "--max-filesize", "150M",
             "--match-filters", "license~='Creative Commons' & age_limit<18 & availability=public & !is_live",
             "-o", f"{RAW}/%(id)s.%(ext)s", f"https://www.youtube.com/watch?v={video_id}"],
            capture_output=True, text=True, timeout=240)
        ok = any(p.suffix in (".webm", ".m4a", ".opus", ".mp4") for p in RAW.glob(f"{video_id}.*"))
        print(json.dumps({"id": video_id, "ok": ok, "error": done.stderr.strip()[:160]}), flush=True)
        wall_hits = wall_hits + 1 if WALL in done.stderr else 0
        if wall_hits >= 3:
            print("STOPPED: YouTube asks for a sign-in", flush=True)
            return
        time.sleep(PAUSE_SEC)
    print("FINISHED", flush=True)


main()
