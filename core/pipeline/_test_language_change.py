import unittest
from types import SimpleNamespace

from core.components.registry import Transcribed
from core.components.transcription.cohere.transcriber import CohereTranscriber
from core.pipeline.memory import ConversationMemory
from core.pipeline.quality_gate import QualityGate


def transcriber(languages, **options):
    cfg = SimpleNamespace(stity=SimpleNamespace(commit=SimpleNamespace(enable_dot_commit=True)))
    t = CohereTranscriber(CohereTranscriber.validate({"model": "m", "port": 1, **options}), cfg=cfg)
    t.start(languages=languages)
    return t


class LanguageChangeTest(unittest.IsolatedAsyncioTestCase):
    async def open(self, t):
        async def send(op, payload):
            return {"final": "", "pending": "", "language": ""}

        t._send = send
        await t._open_stream(b"")

    async def test_an_added_language_counts_at_once_and_a_dropped_one_leaves_after_the_line(self):
        t = transcriber(["ko", "en"], open_languages=True, detect_language=True)
        t.set_languages(["ko", "fr"])
        self.assertEqual(t.home_languages, ["ko", "fr"])
        self.assertEqual(t.met_languages, {"ko", "en", "fr"})
        await self.open(t)
        self.assertEqual(t.met_languages, {"ko", "fr"})

    async def test_a_language_added_back_before_the_line_ends_stays(self):
        t = transcriber(["ko", "en"], open_languages=True, detect_language=True)
        t.set_languages(["ko"])
        t.set_languages(["ko", "en"])
        await self.open(t)
        self.assertEqual(t.met_languages, {"ko", "en"})

    def test_a_closed_list_follows_the_room(self):
        t = transcriber(["ko", "en"], detect_language=True)
        t.set_languages(["ko", "en", "fr"])
        self.assertEqual(t.candidates, ["ko", "en", "fr"])

    def test_a_language_it_cannot_stream_changes_nothing(self):
        t = transcriber(["ko", "en"], detect_language=True)
        t.set_languages(["ko", "ja"])
        self.assertEqual((t.home_languages, t.candidates), (["ko", "en"], ["ko", "en"]))

    def test_the_translator_trusts_an_added_language_and_keeps_its_lines(self):
        memory, gate = ConversationMemory(), QualityGate(min_confidence=-0.5, newcomer_confidence=-0.25, unclear_confidence=-0.25)
        memory.reset(languages=["ko"], target_lang="en")
        memory.remember(Transcribed(original="안녕하세요 여러분", language="ko", commit_reason="dot", decision_audio_sec=0, committed_elapsed_sec=0, confidence=-0.1), "안녕하세요 여러분", gate)
        memory.set_languages(["ko", "fr"], "en")
        self.assertEqual(memory.met_languages, {"ko", "en", "fr"})
        self.assertEqual(memory.said_so_far, ["안녕하세요 여러분"])
        memory.set_languages(["fr"], "en")
        self.assertEqual(memory.met_languages, {"en", "fr"})


if __name__ == "__main__":
    unittest.main()
