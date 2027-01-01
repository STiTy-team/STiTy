import os
import socket
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from app import startup
from app.config import TtsSettings, load_config
from core.components.needs import Level

ROOT = Path(__file__).resolve().parents[2]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.environment = {
            "STITY_STITY__PIPELINE": "mock",
            "STITY_TTS__ENABLED": "false",
            "STITY_SERVER__HOST": "127.0.0.1",
            "STITY_SERVER__PORT": str(free_port()),
        }

    def config(self, **tts):
        with patch.dict(os.environ, self.environment):
            return load_config().model_copy(update={"tts": TtsSettings(**tts)})

    def run_check(self, **environment):
        return subprocess.run(
            [sys.executable, "-m", "app", "--check"],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": "server:.", **self.environment, **environment},
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_the_mock_pipeline_starts_with_no_complaints(self):
        done = self.run_check()
        self.assertEqual((done.returncode, done.stdout), (0, "mock can start.\n"), done.stderr)
        self.assertEqual(done.stderr, "")

    def test_a_config_mistake_is_one_sentence_and_a_failed_exit(self):
        done = self.run_check(STITY_STITY__PIPELINE="nope")
        self.assertEqual(done.returncode, 2)
        self.assertIn("nope", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_a_port_in_use_stops_the_server(self):
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            port = str(other.getsockname()[1])
            done = self.run_check(STITY_SERVER__PORT=port)
        self.assertEqual(done.returncode, 2)
        self.assertIn(f"127.0.0.1:{port}", done.stderr)

    def test_speech_is_checked_only_when_it_is_on(self):
        absent = Path("/nowhere")
        with patch("core.components.tts.client.DEFAULT_SUPERTONIC_DIR", absent):
            self.assertEqual(startup.missing(self.config()), [])
            found = startup.missing(self.config(enabled=True, python_bin="/nowhere/python"))
        self.assertEqual([m.level for m in found], [Level.WARN, Level.WARN])
        self.assertIn("Speech would be off", found[0].what)
        self.assertIn("/nowhere/python", found[1].what)

    def test_matching_voices_needs_a_pipeline_that_labels_speakers(self):
        found = startup.missing(self.config(enabled=True, match_speaker=True))
        self.assertTrue(any("does not label speakers" in m.what for m in found))


if __name__ == "__main__":
    unittest.main()
