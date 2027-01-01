import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services import recording
from app.services.recording import SessionRecording


def no_space(*_, **__):
    raise OSError(28, "No space left on device")


class RecordingOnAFullDiskTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "r"

    def test_a_recording_keeps_audio_and_messages(self):
        session = SessionRecording(self.folder, {"participantId": "p"})
        session.audio(bytes(32000))
        session.message("in", {"type": "start"})
        session.close()
        event = json.loads((self.folder / "events.jsonl").read_text())
        self.assertEqual((event["message"], event["audioSeconds"]), ({"type": "start"}, 1.0))
        self.assertEqual(json.loads((self.folder / "meta.json").read_text())["audioSeconds"], 1.0)

    def test_closing_writes_one_row_per_line(self):
        session = SessionRecording(self.folder, {})
        final = {
            "type": "final", "segmentId": 1, "targetLang": "en", "start": "00:00", "end": "00:02",
            "original": "안녕하세요", "translation": "Hello", "language": "ko",
            "commitReason": "dot", "unclear": False, "speaker": "Speaker 1",
        }
        session.message("out", final, {"confidence": -0.1, "speakerScores": [0.8, 0.2]})
        session.close()
        rows = [json.loads(line) for line in (self.folder / "lines.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["translation"], rows[0]["confidence"]), ("Hello", -0.1))
        self.assertEqual(rows[0]["voiceScores"], [0.8, 0.2])

    def test_a_full_disk_ends_the_recording_without_an_error(self):
        session = SessionRecording(self.folder, {})
        with (
            patch.object(session._audio, "writeframes", no_space),
            patch.object(recording, "write_json", no_space),
            self.assertLogs(recording.log) as logs,
        ):
            session.audio(bytes(320))
            session.audio(bytes(320))
            session.message("out", {})
            session.close()
        self.assertEqual([r.getMessage().split()[0] for r in logs.records], ["Stopped", "Failed"])


if __name__ == "__main__":
    unittest.main()
