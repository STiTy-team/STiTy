"""One readable row per line of a recorded conversation, from the messages the recording kept.

    python -m app.services.line_log <recording folder>
"""

import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path

from core.utils.json import dumps


def _letters(text: str) -> str:
    return re.sub(r"\W", "", text).casefold()


class LineLog:
    def __init__(self) -> None:
        self._rows: dict[tuple[int, str], dict] = {}
        self._asked: dict[str, dict] = {}
        self._speech: list[dict] = []
        self._clips: dict[str, dict] = {}

    def add(self, event: dict) -> None:
        message = event["message"]
        handle = {
            "final": self._final,
            "fold": self._fold,
            "speak": self._speak,
            "speech": self._heard,
            "speech_failed": self._failed,
        }.get(message.get("type"))
        if handle is not None:
            handle(event["t"], message, event.get("facts") or {})

    def rows(self) -> list[dict]:
        rows = []
        for row in self._rows.values():
            row = {**row, "translation": " ".join(part["text"] for part in row["parts"])}
            row["missing"] = self._why_missing(row)
            rows.append(row)
        return rows + [{"line": None, "spoken": [clip]} for clip in self._speech if clip["line"] is None]

    def _row(self, message: dict) -> dict:
        return self._rows.setdefault(
            (message["segmentId"], message["targetLang"]),
            {
                "line": message["segmentId"],
                "targetLang": message["targetLang"],
                "start": message["start"],
                "end": "",
                "language": message["language"],
                "speakerFirst": "",
                "speakerLast": "",
                "confidence": None,
                "voiceScores": [],
                "singing": None,
                "commitReason": "",
                "original": "",
                "parts": [],
                "shownAt": None,
                "translatedAt": None,
                "unclear": False,
                "pending": False,
                "spoken": [],
            },
        )

    def _final(self, t: float, message: dict, facts: dict) -> None:
        row = self._row(message)
        speaker = message.get("speaker") or ""
        row["speakerFirst"] = row["speakerFirst"] or speaker
        row["speakerLast"] = speaker or row["speakerLast"]
        translation = message["translation"].strip()
        if translation:
            row["parts"].append({"at": t, "text": translation, "early": not message["original"]})
        if not message["original"]:
            return
        row.update(
            end=message["end"],
            language=message["language"],
            original=message["original"],
            commitReason=message["commitReason"],
            unclear=message["unclear"],
            pending=bool(message.get("pending")),
            confidence=facts.get("confidence"),
            voiceScores=facts.get("speakerScores") or [],
            singing=facts.get("singing"),
        )
        row["shownAt"] = row["shownAt"] or t
        if not row["pending"]:
            row["translatedAt"] = t

    def _fold(self, t: float, message: dict, facts: dict) -> None:
        row = self._rows.get((message["segmentId"], message["targetLang"]))
        if row is not None:
            row["folded"] = {"at": t, "text": message["replacement"]}

    def _speak(self, t: float, message: dict, facts: dict) -> None:
        line = self._line_saying(message["text"], message["language"])
        clip = {
            "line": line and line["line"],
            "text": message["text"],
            "speaker": message.get("speaker") or "",
            "rate": message["rate"],
            "askedAt": t,
            "firstSoundAt": None,
            "seconds": 0.0,
            "voices": [],
            "failed": "",
        }
        self._speech.append(clip)
        self._clips[message["utteranceId"]] = clip
        if line is not None:
            line["spoken"].append(clip)

    def _heard(self, t: float, message: dict, facts: dict) -> None:
        clip = self._clips.get(message["utteranceId"])
        if clip is None:
            return
        clip["firstSoundAt"] = clip["firstSoundAt"] or t
        clip["seconds"] = round(clip["seconds"] + message.get("audioSeconds", 0.0), 3)
        if facts and facts not in clip["voices"]:
            clip["voices"].append(facts)

    def _failed(self, t: float, message: dict, facts: dict) -> None:
        clip = self._clips.get(message["utteranceId"])
        if clip is not None:
            clip["failed"] = message["reason"]

    def _line_saying(self, text: str, language: str) -> dict | None:
        wanted = _letters(text)
        for row in reversed(self._rows.values()):
            said = _letters("".join(part["text"] for part in row["parts"]))
            if wanted and row["targetLang"] == language.split("-")[0] and (wanted in said or said and said in wanted):
                return row
        return None

    @staticmethod
    def _why_missing(row: dict) -> str:
        if row["parts"] or row["language"] == row["targetLang"] or not row["targetLang"]:
            return ""
        if row["unclear"]:
            return "unclear"
        return "still waiting" if row["pending"] else "not translated"


def line_rows(events: Iterable[dict]) -> list[dict]:
    log = LineLog()
    for event in events:
        log.add(event)
    return log.rows()


def write_line_log(directory: Path) -> Path:
    """Rebuilt from the saved messages, so a recording that was cut off still gets its rows."""
    events = []
    for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    path = directory / "lines.jsonl"
    path.write_text("".join(dumps(row) + "\n" for row in line_rows(events)), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_line_log(Path(sys.argv[1])))
