import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services.build import server_build
from app.services.line_log import line_rows, write_line_log


def final(line=1, original="", translation="", at=1.0, facts=None, **more):
    message = {
        "type": "final", "segmentId": line, "targetLang": "en", "start": "00:00", "end": "00:03",
        "original": original, "translation": translation, "language": "ko",
        "commitReason": "dot", "unclear": False, "speaker": "Speaker 1", **more,
    }
    return {"t": at, "message": message, "facts": facts or {}}


def event(at, facts=None, **message):
    return {"t": at, "message": message, "facts": facts or {}}


def speak(at, text, id="u1", speaker="Speaker 1"):
    return event(at, type="speak", utteranceId=id, text=text, language="en", rate=1.0, speaker=speaker)


class LineRowTests(unittest.TestCase):
    def test_early_pieces_and_the_rest_make_one_row(self):
        [row] = line_rows([
            final(translation="The English came out", at=1.0, speaker="Speaker 2"),
            final(original="영어는 나왔어요", translation="out right now.", at=2.5,
                  facts={"confidence": -0.2, "speakerScores": [0.7, 0.3], "singing": -0.6}),
        ])
        self.assertEqual(row["translation"], "The English came out out right now.")
        self.assertEqual([part["early"] for part in row["parts"]], [True, False])
        self.assertEqual((row["speakerFirst"], row["speakerLast"]), ("Speaker 2", "Speaker 1"))
        self.assertEqual((row["confidence"], row["voiceScores"], row["singing"]), (-0.2, [0.7, 0.3], -0.6))
        self.assertEqual((row["shownAt"], row["translatedAt"], row["missing"]), (2.5, 2.5, ""))

    def test_a_late_translation_fills_the_same_row(self):
        rows = line_rows([
            final(original="네", at=1.0, pending=True), final(original="네", translation="Yes", at=4.0)
        ])
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["shownAt"], rows[0]["translatedAt"]), (1.0, 4.0))

    def test_a_row_says_why_its_translation_is_missing(self):
        rows = line_rows([
            final(1, "음", unclear=True), final(2, "네", pending=True), final(3, "아니요"),
            final(4, "Okay", language="en"),
        ])
        self.assertEqual(
            [row["missing"] for row in rows], ["unclear", "still waiting", "not translated", ""]
        )

    def test_a_clip_shows_every_voice_it_was_spoken_in(self):
        man, woman = {"voice": "M1", "fallback": ""}, {"voice": "F1", "fallback": "no speaker"}
        [row] = line_rows([
            final(original="좋아요", translation="Sounds good. See you.", at=1.0),
            speak(1.1, "Sounds good. See you."),
            event(1.4, man, type="speech", utteranceId="u1", audioSeconds=0.8),
            event(1.6, woman, type="speech", utteranceId="u1", audioSeconds=0.5),
        ])
        [clip] = row["spoken"]
        self.assertEqual((clip["firstSoundAt"], clip["seconds"]), (1.4, 1.3))
        self.assertEqual(clip["voices"], [man, woman])

    def test_speech_goes_to_the_latest_line_that_says_it(self):
        rows = line_rows([
            final(1, "네", "Yes."), final(2, "네", "Yes."), speak(3.0, "yes"),
            event(3.5, type="speech_failed", utteranceId="u1", reason="too_late"),
        ])
        self.assertEqual([len(row["spoken"]) for row in rows], [0, 1])
        self.assertEqual(rows[1]["spoken"][0]["failed"], "too_late")

    def test_speech_that_no_line_shows_gets_a_row_of_its_own(self):
        rows = line_rows([final(1, "네", "Yes."), speak(3.0, "Something else")])
        self.assertEqual([row["line"] for row in rows], [1, None])

    def test_a_recording_that_was_cut_off_still_gets_its_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "events.jsonl").write_text(
                json.dumps(final(original="네", translation="Yes")) + '\n{"t": 3, "mess', encoding="utf-8"
            )
            rows = write_line_log(Path(folder)).read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(rows[0])["translation"], "Yes")


class BuildTests(unittest.TestCase):
    def setUp(self):
        server_build.cache_clear()
        self.addCleanup(server_build.cache_clear)

    def test_it_is_the_commit(self):
        self.assertRegex(server_build(), r"^[0-9a-f]{8,}\+?$")

    def test_a_server_without_git_can_be_told(self):
        with patch.dict(os.environ, {"STITY_BUILD": "abc12345"}):
            self.assertEqual(server_build(), "abc12345")

    def test_no_git_is_not_an_error(self):
        with patch("subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(server_build(), "unknown")


if __name__ == "__main__":
    unittest.main()
