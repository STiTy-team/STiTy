import asyncio
import unittest

from core.components.registry import Partial, Transcribed, Translated
from core.components.transcription.cohere.transcriber import CohereTranscriber
from core.pipeline import _settings
from core.pipeline.revising_processor import RevisingTranslationProcessor

MIXED = "Thanks. 그리고 부산 가시면 에스탈티도 있거든요."


class _Translator:
    def __init__(self):
        self.asked = []

    def start(self, **_):
        pass

    async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
        self.asked.append(text)
        return "And there is one in Busan.", source_lang or "ko"


def _run(*items, languages=("ko", "en"), **settings):
    translator = _Translator()
    processor = RevisingTranslationProcessor(
        {"translation": translator}, settings={"early_speak": True, "sentence_slot": True, **settings}
    )
    processor.start(languages=list(languages), target_lang="en")

    async def run():
        out = []
        for item in items:
            out += await processor.process(item)
        return out

    spoken = [o.translation for o in asyncio.run(run()) if isinstance(o, Translated) and o.translation]
    return translator.asked, spoken


def _open(text=MIXED, language="ko", **more):
    return Partial(text=text, language=language, seq=1, confirmed=text[:-1], ready_end=text[-1], **more)


class LiveGuardTests(unittest.TestCase):
    def test_a_line_in_two_languages_is_not_drafted_or_spoken_early(self):
        self.assertEqual(_run(_open(mixes_languages=True)), ([], []))
        self.assertEqual(len(_run(_open())[1]), 1)

    def test_a_new_language_waits_for_its_first_finished_line(self):
        french = "Bonjour tout le monde ici."
        self.assertEqual(_run(_open(french, "fr"), newcomer_confidence=0.5), ([], []))
        self.assertEqual(len(_run(_open(french, "fr"))[1]), 1)
        self.assertEqual(len(_run(_open("저는 내일 부산에 갑니다."), newcomer_confidence=0.5)[1]), 1)
        finished = Transcribed("Bonjour tout le monde.", "fr", "dot", 3.0, 3.1, confidence=0.9)
        self.assertEqual(len(_run(finished, _open(french, "fr"), newcomer_confidence=0.5)[1]), 2)


    def test_after_a_sung_line_the_next_line_is_drafted_but_waits_for_its_end_to_be_spoken(self):
        def finished(singing, reason="dot"):
            return Transcribed("저는 어제 왔어요.", "ko", reason, 3.0, 3.1, confidence=0.9, singing=singing)

        after = lambda *lines: len(_run(*lines, _open("저는 내일 부산에 갑니다."))[1]) - len(lines)
        self.assertEqual([after(finished(score)) for score in (None, -0.8, 0.2)], [1, 1, 0])
        self.assertEqual(after(finished(0.2), finished(-0.8)), 1)
        self.assertEqual(after(finished(0.2), finished(None, "overlap")), 0)
        self.assertEqual(len(_run(finished(0.2), _open("저는 내일 부산에 갑니다."))[0]), 2)

    def test_a_sentence_the_recognizer_would_not_cut_yet_is_not_drafted(self):
        short = _open("Wait, 이모?", "ko")
        rules = {"min_src_words": 3, "src_step_words": 1, "early_speak": False}
        self.assertEqual(_run(short, min_commit_words=4, **rules)[0], [])
        self.assertEqual(_run(short, min_commit_words=2, **rules)[0], ["Wait, 이모?"])

    def test_the_translator_is_told_where_the_recognizer_cuts(self):
        resolved = {"pipeline": {"agree_k": 2}, "parts": {"transcription": {"kwargs": {"min_commit_words": 4}}}}
        self.assertEqual(_settings(resolved), {"agree_k": 2, "min_commit_words": 4})


    def test_a_translated_line_with_foreign_words_keeps_its_language(self):
        processor = RevisingTranslationProcessor({"translation": _Unsure()}, settings={"translate_mixed": True})
        processor.start(languages=["ko", "en"], target_lang="en")
        for reason in ("dot", "overlap"):
            said = asyncio.run(processor.process(Transcribed("영어로는 인풋 is king.", "en", reason, 1.0, 1.0)))
            self.assertEqual([(x.translation, x.language) for x in said], [("And there is one in Busan.", "en")])


class _Unsure(_Translator):
    async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
        return (await super().translate(text, target_lang, source_lang))[0], source_lang or ""


class MixedLineTests(unittest.TestCase):
    def _mixes(self, confirmed, languages, pending="", **settings):
        transcriber = CohereTranscriber(CohereTranscriber.validate(settings, kind="transcription"), cfg=None)
        transcriber.confirmed, transcriber.pending = confirmed, pending
        transcriber.confirmed_languages = languages
        transcriber.word_language_heard = lambda: "ko"
        return transcriber._mixes_languages()

    def test_a_switch_is_seen_even_in_words_not_yet_confirmed(self):
        later = MIXED.split(maxsplit=1)[1]
        self.assertTrue(self._mixes("Thanks.", ["en"], later, split_language_turns=True))
        self.assertFalse(self._mixes("Thanks.", ["en"], later))

    def test_an_english_name_inside_korean_is_not_a_switch(self):
        words = "QA 한 사이클 더 돌리면 되니까"
        self.assertFalse(self._mixes(words, ["ko"] * 6, split_language_turns=True))
        english = "Because if you're adding another QA cycle,"
        self.assertTrue(self._mixes(f"{english} {words}", ["en"] * 13, split_language_turns=True))


if __name__ == "__main__":
    unittest.main()
