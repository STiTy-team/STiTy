import unittest

from core.components.registry import Transcribed
from core.pipeline.memory import ConversationMemory
from core.pipeline.quality_gate import QualityGate


class SpeakerMemoryTests(unittest.TestCase):
    def test_speaker_attributed_bilingual_memory_opt_in(self):
        mem = ConversationMemory()
        mem.reset(languages=["ko", "en"], target_lang="en")
        gate = QualityGate()
        t1 = Transcribed("안녕하세요.", "ko", "dot", 1.0, 1.2, confidence=-0.05, speaker="Speaker 1")
        t2 = Transcribed("Hi, I'm Emma.", "en", "dot", 2.5, 2.7, confidence=-0.04, speaker="Speaker 2")
        mem.remember(t1, t1.original, gate)
        mem.record_translation(t1.original, "Hello.")
        mem.remember(t2, t2.original, gate)
        self.assertEqual(mem.context_snapshot(), ["안녕하세요.", "Hi, I'm Emma."])
        self.assertEqual(mem.context_snapshot(with_translations=True), ["안녕하세요. => Hello.", "Hi, I'm Emma."])
        self.assertEqual(
            mem.context_snapshot(with_translations=True, with_speakers=True),
            ["[S1 (ko): 안녕하세요. => Hello.]", "[S2 (en): Hi, I'm Emma.]"],
        )

    def test_a_sung_line_is_not_remembered_and_unlocks_no_language(self):
        memory = ConversationMemory()
        memory.reset(languages=["ko"], target_lang="en")
        gate = QualityGate(min_confidence=-0.5, newcomer_confidence=-0.25, unclear_confidence=-0.25)
        words = "きょうも あなたを まっています いつまでも"
        sung = Transcribed(words, "ja", "dot", 1.0, 1.2, confidence=-0.05, singing=0.4)
        memory.remember(sung, sung.original, gate)
        self.assertEqual(memory.context_snapshot(), [])
        self.assertNotIn("ja", memory.met_languages)
        spoken = Transcribed(words, "ja", "dot", 1.0, 1.2, confidence=-0.05, singing=-0.9)
        memory.remember(spoken, spoken.original, gate)
        self.assertIn("ja", memory.met_languages)

    def test_a_language_nobody_announced_needs_a_first_line_of_four_words(self):
        gate = QualityGate(newcomer_confidence=-0.25)
        home = frozenset({"ko", "en"})
        for words, unproven in (("Xin chào bạn", True), ("Xin chào các bạn", False), ("ありがとう。", True)):
            line = Transcribed(words, "vi", "dot", 1.0, 1.2, confidence=-0.05)
            self.assertEqual(gate.is_unproven(line, home, home), unproven, words)
        self.assertFalse(gate.is_unproven(line, home | {"vi"}, home))


if __name__ == "__main__":
    unittest.main()
