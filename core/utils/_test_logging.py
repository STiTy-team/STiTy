import io
import os
import unittest
from unittest.mock import patch

from rich.console import Console

from core.utils import logging


class FullDisk(io.StringIO):
    full = True

    def write(self, text):
        if self.full:
            raise OSError(28, "No space left on device")
        return super().write(text)


class LoggingTest(unittest.TestCase):
    def logger(self, file):
        log = logging.getLogger("stity.test.logging")
        log.propagate = False
        log.setLevel(logging.INFO)
        handler = logging.ConsoleHandler(Console(file=file))
        log.addHandler(handler)
        self.addCleanup(log.removeHandler, handler)
        return log

    def test_what_people_said_shows_only_its_length(self):
        out = io.StringIO()
        log = self.logger(out)
        with patch.dict(os.environ):
            os.environ.pop(logging.SHOW_SPEECH_FLAG, None)
            log.info("[DEDUP-SKIP] text=%r", logging.said("my secret"))
            self.assertIn("text=<9 chars>", out.getvalue())
            self.assertNotIn("secret", out.getvalue())
            os.environ[logging.SHOW_SPEECH_FLAG] = "1"
            log.info("[DEDUP-SKIP] text=%r", logging.said("my secret"))
        self.assertIn("text='my secret'", out.getvalue())

    def test_a_full_disk_loses_the_line_without_an_error(self):
        disk = FullDisk()
        log = self.logger(disk)
        self.assertFalse(logging.tell(log, logging.INFO, "[A] %d", 1))
        disk.full = False
        self.assertTrue(logging.tell(log, logging.INFO, "[A] %d", 2))
        self.assertEqual(disk.getvalue(), "INFO:     A 2\n")

    def test_a_line_below_the_level_reached_nobody(self):
        self.assertFalse(logging.tell(self.logger(io.StringIO()), logging.DEBUG, "quiet"))


if __name__ == "__main__":
    unittest.main()
