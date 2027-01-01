import asyncio
import unittest

from bench.dataset import Item, _main_languages
from core.components.registry import Draft, Partial, Transcribed, Translated
from core.pipeline.revise import RevisingCascadePipeline
from core.pipeline.revising_processor import RevisingTranslationProcessor

from app.models.conversation import Conversation, Inbox, Participant
from app.services.conversation.workers import TranslationWorker

SETTINGS = RevisingCascadePipeline.validate(
    {
        "min_src_words": 3,
        "src_step_words": 1,
        "min_emit_words": 3,
        "clause_snap": True,
        "force_prefix": True,
        "tail_mask": True,
        "max_wait_words": 4,
        "draft_pending": True,
        "head_start": True,
        "sentence_slot": True,
        "early_speak": True,
        "clause_emit": True,
        "min_confidence": -0.5,
        "newcomer_confidence": -0.25,
        "unclear_confidence": -0.25,
        "translate_mixed": True,
        "context_with_translations": True,
        "context_with_speakers": True,
        "number_check": True,
        "stream_drafts": True,
    }
)


def open_line(confirmed, pending="", language="ko", **more):
    text = f"{confirmed} {pending}".strip()
    return Partial(text, language, 1, confirmed=confirmed, pending=pending, **more)


def cut(text, language="ko", confidence=-0.1, speaker="Speaker 1", reason="dot"):
    return Transcribed(text, language, reason, 1.0, 1.0, confidence, speaker)


TALK = [
    [open_line("제가 어제", "친구들이랑 연세대에")],
    [open_line("제가 어제 친구들이랑 연세대에 갔는데", "사람이 너무")],
    [cut("제가 어제 친구들이랑 연세대에 갔는데 사람이 너무 많았어요."), open_line("")],
    [open_line("How are", "you doing today?", "en")],
    [cut("How are you doing today?", "en", speaker="Speaker 2")],
    [open_line("회의는 세 시에", "시작합니다.")],
    [open_line("회의는 세 시에", "시작합니다.", ready_end="시작합니다.")],
    [cut("회의는 세 시에 시작합니다.")],
    [open_line("지금 잘 안 들리는 말이"), open_line("")],
    [cut("아마 그럴 거예요 그쵸.", confidence=-0.3), cut("음 어 그게.", confidence=-0.9)],
    [cut("영어로는 인풋 is king.", "en"), cut("같이 말한 줄.", reason="overlap")],
]


class WordByWord:
    def __init__(self):
        self.asked = []

    def start(self, **_):
        pass

    async def close(self):
        pass

    async def translate(self, text, target_lang, source_lang=None, context=None, prefix="", on_delta=None):
        self.asked.append((text, target_lang, prefix, tuple(context)))
        words = [f"{target_lang}-{word}" for word in text.split()][len(prefix.split()) :]
        for _ in range(3):
            await asyncio.sleep(0)
        if on_delta is not None:
            on_delta(" ".join(words[:2]))
        return " ".join(words), source_lang or ""


class StuckOnDrafts(WordByWord):
    """Never answers open words, unless they are a whole line already or never become one."""

    ANSWERED = {record.original for chunk in TALK for record in chunk if isinstance(record, Transcribed)} | {"지금 잘 안 들리는"}

    async def translate(self, text, target_lang, *args, **kw):
        if text not in self.ANSWERED:
            if "on_delta" in kw:
                kw["on_delta"]("half a")
            self.asked.append((text, target_lang, "never answered"))
            await asyncio.Event().wait()
        return await super().translate(text, target_lang, *args, **kw)


class Recorded:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def start(self, **_):
        pass

    async def transcribe(self, _):
        return self.chunks.pop(0)

    async def finish(self):
        return []


def what_appeared(record):
    if isinstance(record, Translated):
        return (record.original, record.translation, record.language, record.commit_reason, record.unclear, record.speaker)
    return (record.text, record.translation, record.committed_translation, record.language)


async def until_quiet():
    for _ in range(100):
        await asyncio.sleep(0)


async def on_the_server(chunks, lang, translator):
    room = Conversation("ROOM")
    room.add(Participant(id="p", inbox=Inbox(size=None), lang="ko", target_lang="en"))
    appeared = []
    processor = RevisingTranslationProcessor({"translation": translator}, settings=SETTINGS)
    worker = TranslationWorker(room, lang, processor)
    room.subscribe(inbox := Inbox(size=None), [lang])
    for chunk in chunks:
        for record in chunk:
            room.publish(room.stamp(record, 0.0, 1.0))
        await until_quiet()
    await worker.settle()
    await worker.close()
    inbox.end()
    while (event := await inbox.get()) is not None:
        record = event.record
        if getattr(record, "target_lang", "") == lang and (isinstance(record, Translated) or record.translation):
            appeared.append(what_appeared(record))
    return appeared, translator.asked


async def on_the_bench(chunks, lang, translator):
    pipe = RevisingCascadePipeline(
        SETTINGS, parts={"transcription": Recorded(chunks), "translation": translator}, cfg=None
    )
    pipe.start(languages=["ko", "en"], target_lang="en", own_lang="ko")
    made = []
    for _ in chunks:
        made += await pipe.listen(b"\0" * 6400)
        await until_quiet()
    made += await pipe.finish()
    appeared = [
        what_appeared(x) for x in made if isinstance(x, (Draft, Translated)) and x.target_lang == lang
    ]
    return appeared, [asked for asked in translator.asked if asked[1] == lang]


class BenchRunsTheServerTest(unittest.TestCase):
    def test_the_same_talk_gives_the_same_requests_and_the_same_text_in_the_same_order(self):
        all_at_once = [[record for chunk in TALK for record in chunk]]
        for name, chunks, translator in (
            ("as spoken", TALK, WordByWord),
            ("translator behind", all_at_once, WordByWord),
            ("drafts overtaken", TALK, StuckOnDrafts),
        ):
            for lang in ("en", "ko"):
                with self.subTest(name, lang=lang):
                    server = asyncio.run(on_the_server(chunks, lang, translator()))
                    bench = asyncio.run(on_the_bench(chunks, lang, translator()))
                    self.assertGreater(len(server[0]), 1)
                    self.assertEqual(server[1], bench[1])
                    self.assertEqual(server[0], bench[0])


class AnnouncedLanguagesTest(unittest.TestCase):
    def test_only_the_main_languages_of_a_talk_are_announced(self):
        def talk(*spoken):
            return _main_languages([Item(str(i), None, 1.0, lang, "talk", "") for i, lang in enumerate(spoken)])

        self.assertEqual(talk("ko", "ko", "en"), ("ko", "en"))
        self.assertEqual(talk(*["ko"] * 9, "ja"), ("ko",))
        self.assertEqual(talk(*["ja"] * 3, "ko"), ("ja", "ko"))


if __name__ == "__main__":
    unittest.main()
