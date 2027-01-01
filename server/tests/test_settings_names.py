import os
import unittest
from unittest.mock import patch

from app.config import TtsSettings, load_config


class SettingsNamesTests(unittest.TestCase):
    def refusal(self, **names):
        with patch.dict(os.environ, names), self.assertRaises(ValueError) as caught:
            load_config()
        return str(caught.exception)

    def test_a_misspelt_setting_is_named(self):
        self.assertIn("enabld", self.refusal(STITY_TTS__ENABLD="true").lower())
        self.assertIn("STITY_TSS__ENABLED", self.refusal(STITY_TSS__ENABLED="true"))

    def test_a_misspelt_name_in_the_file_is_refused(self):
        with self.assertRaises(ValueError):
            TtsSettings(enabeld=True)

    def test_right_names_and_names_of_other_tools_pass(self):
        with patch.dict(os.environ, {"STITY_TTS__ENABLED": "true", "STITY_BENCH_PACE": "fast"}):
            self.assertTrue(load_config().tts.enabled)


if __name__ == "__main__":
    unittest.main()
