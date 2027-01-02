import asyncio
import base64
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.components.echo._test_reference import heard_in_room, voice
from core.components.registry import Partial, Transcribed
from core.pipeline.revise import RevisingTranslationProcessor
from core.utils.audio import SAMPLING_RATE, to_pcm_bytes

from app.config import TtsSettings
from app.models.audio import ConversationAudio
from app.models.conversation import (
    Conversation,
    FinalOutput,
    Inbox,
    Participant,
    PartialTranscript,
    SpeechChunk,
    SpeechHurried,
)
from app.services import echo as echo_module
from app.services.conversation import workers
from app.services.conversation.conversation import ConversationService
from app.services.conversation.session import ConversationSession
from app.services.copilot import CopilotCollector
from app.services.echo import RoomEcho
from app.services.metrics import WaterfallMetrics

OURS = "예약은 김태호 이름으로 되어 있습니다."
OURS_EN = "The reservation is under Kim Taeho."
THEIRS = "좋아요, 그럼 여섯 명으로 바꿔 주세요."
THEIRS_EN = "Good, then change it to six people."
SETTINGS = {
    "min_src_words": 3,
    "src_step_words": 1,
    "force_prefix": True,
    "draft_pending": True,
    "sentence_slot": True,
    "early_speak": True,
}


class FakeTranslator:
    degraded = False

    def __init__(self):
        self.contexts = []

    def start(self, **_):
        pass

    async def close(self):
        pass

    async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
        self.contexts.append((text, list(context or [])))
        whole = {OURS: OURS_EN, THEIRS: THEIRS_EN}[text]
        return whole.removeprefix(prefix).strip(), source_lang or "ko"


class ScriptedRecognizer:
    parts: dict = {}

    def __init__(self, script, *, bargein_result=None):
        self.script = dict(script)
        self.bargein_result = bargein_result
        self.bargein_calls = 0

    def start(self, **_):
        pass

    async def process(self, chunk):
        end = round(chunk.start + 0.2, 1)
        return [r for at in sorted(self.script) if at <= end for r in self.script.pop(at)]

    async def finish(self):
        return [r for at in sorted(self.script) for r in self.script.pop(at)]

    async def recover_echo_bargein(self, mic_audio, ref_audios, spoken_text):
        self.bargein_calls += 1
        return self.bargein_result

    async def close(self):
        pass


def partial(text, seq, *, ready=False):
    return Partial(
        text=text,
        language="ko",
        seq=seq,
        pending=text,
        ready_end_eol=text if ready else "",
        vad_silence_sec=0.35 if ready else 0.0,
        decode_step=seq,
    )


def line(text, start, seq):
    return {
        start + 1.0: [partial(text, seq)],
        start + 2.0: [partial(text, seq + 1, ready=True)],
        start + 3.2: [Transcribed(text, "ko", "vad", start + 3.2, 0.0, speaker="Speaker 1")],
    }


def speech_chunk(audio, text):
    pcm = base64.b64encode(to_pcm_bytes(audio)).decode()
    return SpeechChunk("1", 0, True, text, SAMPLING_RATE, pcm)


class Voices:
    def __init__(self):
        self.learned = []

    def hear(self, chunk):
        pass

    def learn(self, events):
        self.learned += [e.record.original for e in events if isinstance(e.record, Transcribed)]


class EchoDropTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.metrics = WaterfallMetrics()
        for module in (workers, echo_module):
            patcher = patch.object(module, "METRICS", self.metrics)
            patcher.start()
            self.addCleanup(patcher.stop)

    def count(self, name):
        rows = [r.split()[1] for r in self.metrics.render_prometheus().splitlines() if r.startswith(f"{name} ")]
        return int(rows[0]) if rows else 0

    async def play(
        self,
        script,
        microphone,
        *,
        spoken=None,
        drop=True,
        bargein_result=None,
        settings=SETTINGS,
    ):
        self.room = room = Conversation("ROOM", copilot=CopilotCollector())
        phone = Participant(id="p", inbox=Inbox(), lang="ko", target_lang="en")
        room.add(phone)
        room.audio = ConversationAudio()
        room.open_channel(phone)
        if drop:
            room.echo = RoomEcho(room.audio)
        self.translator, self.voices = FakeTranslator(), Voices()
        self.recognizer = ScriptedRecognizer(script, bargein_result=bargein_result)
        processor = RevisingTranslationProcessor({"translation": self.translator}, settings=settings)
        translation = workers.TranslationWorker(room, "en", processor, copilot=room.copilot)
        recognition = workers.TranscriptionWorker(
            room, self.recognizer, lambda: None, voices=self.voices, echo=room.echo
        )
        session = ConversationSession(SimpleNamespace(), phone)
        session.conversation = room
        got = []

        async def receive():
            async for item in session.events():
                got.append(item)

        receiver = asyncio.create_task(receive())
        if spoken is not None:
            phone.inbox.put_background(spoken)
            async with asyncio.timeout(3):
                while spoken not in got:
                    await asyncio.sleep(0.001)
        for at in range(0, microphone.size, 3200):
            room.push_audio(phone, to_pcm_bytes(microphone[at : at + 3200]))
            await asyncio.sleep(0.002)
        await recognition.close()
        await translation.settle()
        await translation.close()
        phone.inbox.end()
        await receiver
        return got

    def conversation(self):
        ours = voice(1)
        silence = np.zeros(SAMPLING_RATE // 2, np.float32)
        echo, person = heard_in_room(ours), heard_in_room(voice(5), seed=3)
        microphone = np.concatenate([silence, echo, silence, person, silence])
        human_at = round((silence.size * 2 + echo.size) / SAMPLING_RATE, 1)
        script = {**line(OURS, 0.6, 1), **line(THEIRS, round(human_at + 0.2, 1), 10)}
        return script, microphone, speech_chunk(ours, OURS)

    @staticmethod
    def spoken_and_final(got):
        return [(f.original, f.translation) for f in got if isinstance(f, FinalOutput)]

    async def test_echo_line_vanishes_and_the_next_line_is_whole(self):
        script, microphone, spoken = self.conversation()
        got = await self.play(script, microphone, spoken=spoken)
        self.assertEqual(self.spoken_and_final(got), [("", THEIRS_EN), (THEIRS, "")])
        self.assertEqual(self.voices.learned, [THEIRS])
        notes = self.room.copilot.notes("en").export_json()["transcript"]
        self.assertEqual([(t["original"], t["translation"]) for t in notes], [(THEIRS, THEIRS_EN)])
        self.assertFalse([c for text, c in self.translator.contexts if text == THEIRS and OURS in c])
        self.assertEqual(self.count("stity_echo_dropped_total"), 1)
        self.assertEqual(self.count("stity_echo_early_held_total"), 1)
        self.assertEqual(self.count("stity_spoken_early_total"), 1)
        shown = [p for p in got if isinstance(p, PartialTranscript)]
        ours_last = max(i for i, p in enumerate(shown) if p.text == OURS)
        self.assertEqual((shown[ours_last + 1].text, shown[ours_last + 1].translation), ("", ""))

    def test_speech_the_phone_played_faster_is_still_recognised(self):
        ours, step = voice(1), SAMPLING_RATE // 50
        starts = [round(i * step * 1.26) for i in range(int(2.9 * 50 / 1.26))]
        played = np.concatenate([*(ours[s : s + step] for s in starts), ours[starts[-1] + step :]])
        heard = heard_in_room(played)
        decisions = []
        for listener in ("someone else", "p"):
            room = RoomEcho(ConversationAudio())
            room.note_sent(speech_chunk(ours, OURS), "p")
            room.note_hurried(SpeechHurried("1", 0, step, starts, ours.size), listener)
            decisions.append(room._decide([(0.0, heard)], OURS, 0.0, heard.size / SAMPLING_RATE))
        self.assertTrue(decisions[1].is_echo)
        self.assertGreater(decisions[1].audio_match, 2 * decisions[0].audio_match)

    async def test_next_line_is_whole_even_if_an_early_piece_got_out(self):
        script, microphone, spoken = self.conversation()

        async def unnoticed(*_):
            return False

        with patch.object(RoomEcho, "hears_us", unnoticed):
            got = await self.play(script, microphone, spoken=spoken)
        self.assertEqual(
            self.spoken_and_final(got), [("", OURS_EN), ("", THEIRS_EN), (THEIRS, "")]
        )
        notes = self.room.copilot.notes("en").export_json()["transcript"]
        self.assertEqual([t["translation"] for t in notes], [THEIRS_EN])

    async def test_state_is_cleared_while_the_translator_is_degraded(self):
        script, microphone, spoken = self.conversation()
        forgotten = []
        original = RevisingTranslationProcessor.forget_line

        def forget(processor):
            self.translator.degraded = True
            original(processor)
            forgotten.append(list(processor.controller.spoken_tokens))

        with patch.object(RevisingTranslationProcessor, "forget_line", forget):
            got = await self.play(script, microphone, spoken=spoken)
        self.assertEqual(forgotten, [[]])
        self.assertEqual(self.spoken_and_final(got), [(THEIRS, THEIRS_EN)])

    async def test_off_or_nothing_spoken_changes_nothing(self):
        script, microphone, spoken = self.conversation()
        off = await self.play(script, microphone, drop=False)
        quiet = await self.play(script, microphone)
        self.assertEqual(off, quiet)
        self.assertEqual(
            self.spoken_and_final(off),
            [("", OURS_EN), (OURS, ""), ("", THEIRS_EN), (THEIRS, "")],
        )
        self.assertNotIn("echo", self.metrics.render_prometheus())

    async def test_person_over_our_speech_gets_every_word_once(self):
        ours = voice(1)
        silence = np.zeros(SAMPLING_RATE // 2, np.float32)
        both = heard_in_room(ours) + heard_in_room(voice(5), seed=3)
        got = await self.play(
            line(THEIRS, 0.6, 1),
            np.concatenate([silence, both, silence]),
            spoken=speech_chunk(ours, "The reservation is under Kim Taeho."),
        )
        self.assertEqual(self.spoken_and_final(got), [("", THEIRS_EN), (THEIRS, "")])
        self.assertEqual(self.count("stity_echo_early_held_total"), 1)
        self.assertEqual(self.count("stity_echo_dropped_total"), 0)
        self.assertEqual(
            self.count("stity_echo_kept_other_words_total")
            + self.count("stity_echo_kept_someone_else_speaks_total"),
            1,
        )
        first_final = next(i for i, f in enumerate(got) if isinstance(f, FinalOutput))
        shown = [p for p in got[:first_final] if isinstance(p, PartialTranscript)]
        self.assertEqual({p.committed_translation for p in shown}, {""})
        self.assertIn(THEIRS_EN, [p.translation for p in shown])

    async def test_held_early_piece_releases_after_our_voice_ends_without_waiting_for_final(self):
        from core.components.registry import Partial, Translated
        from core.pipeline.base import Processor
        from app.models.conversation import Conversation
        from app.services.conversation import workers

        class FakeEcho:
            audible_until = 1.0
            is_dropped = staticmethod(lambda _e: False)

            def __init__(self):
                self.recent_calls = 0

            async def hears_us(self, _e):
                return True

            async def hears_us_recently(self, _e, _w=2.0):
                self.recent_calls += 1
                return False

        class DummyProc(Processor):
            parts: dict = {}
            def start(self, **_): pass
            def accepts(self, record): return False
            async def process(self, record): return []
            def skip(self, record): pass
            def forget_line(self): pass
            async def close(self): pass

        room = Conversation("ROOM_HOLD")
        room.echo = FakeEcho()
        worker = workers.TranslationWorker(room, "en", DummyProc({}))
        published = []
        worker._publish = lambda ev, out: published.append((ev.ended_at, out.translation))
        try:
            ev1 = room.stamp(Partial(text="hello", language="ko", seq=1), 0.2, 1.2)
            piece1 = Translated(
                original="", translation="Hello", language="ko", target_lang="en",
                commit_reason="early", decision_audio_sec=0.0, committed_elapsed_sec=0.0,
            )
            worker._held.append((ev1, piece1))
            ev_early = room.stamp(Partial(text="hello world", language="ko", seq=2), 0.2, 2.0)
            await worker._maybe_release_held(ev_early)
            self.assertEqual(len(worker._held), 1)
            self.assertEqual(published, [])
            ev_later = room.stamp(Partial(text="hello world today", language="ko", seq=3), 0.2, 2.6)
            await worker._maybe_release_held(ev_later)
            self.assertEqual(len(worker._held), 0)
            self.assertEqual(published, [(1.2, "Hello")])
            self.assertEqual(self.count("stity_echo_hold_released_total"), 1)
        finally:
            await worker.close()

    async def test_failing_check_keeps_lines_and_turns_itself_off_once(self):
        script, microphone, spoken = self.conversation()
        with patch("app.services.echo.EchoDetector.is_echo", side_effect=RuntimeError("broken")) as check:
            with self.assertLogs("app.services.echo", "ERROR") as logs:
                got = await self.play(script, microphone, spoken=spoken)
        self.assertEqual(check.call_count, 1)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(
            [f for f in self.spoken_and_final(got) if f[0]], [(OURS, ""), (THEIRS, "")]
        )
        self.assertEqual(self.count("stity_echo_check_failed_total"), 1)

    async def test_lines_keep_their_order_when_the_check_is_slow(self):
        script, microphone, spoken = self.conversation()
        decide = RoomEcho._decide

        def slow(*args):
            time.sleep(0.05)
            return decide(*args)

        script[max(script)].append(partial("다음", 20))
        with patch.object(RoomEcho, "_decide", slow):
            got = await self.play(script, microphone, spoken=spoken)
        self.assertEqual([f.original for f in got if isinstance(f, FinalOutput) and f.original], [THEIRS])
        self.assertEqual([p.text for p in got if isinstance(p, PartialTranscript) and not p.target_lang][-1], "다음")

    async def test_speech_thrown_away_before_sending_is_not_counted_as_heard(self):
        room = Conversation("ROOM", audio=ConversationAudio())
        room.echo = RoomEcho(room.audio)
        phone = Participant(id="p", inbox=Inbox())
        session = ConversationSession(SimpleNamespace(), phone)
        session.conversation = room
        kept, stopped = speech_chunk(voice(1), "one"), speech_chunk(voice(2), "two")
        phone.inbox.put_background(kept)
        events = session.events()
        self.assertIs(await anext(events), kept)
        phone.inbox.put_background(stopped)
        phone.inbox.discard_background()
        phone.inbox.end()
        self.assertEqual([e async for e in events], [])
        self.assertEqual([chunk for chunk, *_ in room.echo._sent], [kept])
        room.audio.open_channel("p")
        room.audio.push("p", bytes(int(SAMPLING_RATE * 0.2) * 2))
        room.audio.end()
        self.assertTrue((await anext(room.audio.chunks())).over_own_voice)

    async def test_our_voice_reaches_a_listener_before_anyone_opened_a_microphone(self):
        phone = Participant(id="p", inbox=Inbox())
        session = ConversationSession(SimpleNamespace(), phone)
        session.conversation = Conversation("ROOM")
        chunk = speech_chunk(voice(1), "one")
        phone.inbox.put_background(chunk)
        self.assertIs(await anext(session.events()), chunk)

    async def test_echo_bargein_recovers_human_instead_of_dropping_turn(self):
        ours = voice(1)
        silence = np.zeros(SAMPLING_RATE // 2, np.float32)
        both = heard_in_room(ours) + heard_in_room(voice(5), seed=3)
        recovered = Transcribed(THEIRS, "ko", "bargein", 3.8, 0.0, confidence=-0.06, speaker="Speaker 2")
        got = await self.play(
            line(OURS, 0.6, 1),
            np.concatenate([silence, both, silence]),
            spoken=speech_chunk(ours, OURS),
            bargein_result=recovered,
        )
        self.assertEqual(self.recognizer.bargein_calls, 1)
        self.assertEqual(self.count("stity_echo_bargein_recovered_total"), 1)
        self.assertEqual(self.count("stity_echo_dropped_total"), 0)
        self.assertIn((THEIRS, THEIRS_EN), [(f.original, f.translation) for f in got if isinstance(f, FinalOutput)])

    async def test_echo_bargein_drops_cleanly_when_pure_echo_returns_none(self):
        script, microphone, spoken = self.conversation()
        got = await self.play(
            script,
            microphone,
            spoken=spoken,
            bargein_result=None,
        )
        self.assertEqual(self.recognizer.bargein_calls, 1)
        self.assertEqual(self.count("stity_echo_bargein_recovered_total"), 0)
        self.assertEqual(self.count("stity_echo_dropped_total"), 1)
        self.assertEqual(self.spoken_and_final(got), [("", THEIRS_EN), (THEIRS, "")])

    async def test_echo_bargein_skips_duplicate_when_overlap_already_recovered_same_text(self):
        ours = voice(1)
        silence = np.zeros(SAMPLING_RATE // 2, np.float32)
        both = heard_in_room(ours) + heard_in_room(voice(5), seed=3)
        script = line(OURS, 0.6, 1)
        script[max(script)].append(Transcribed(THEIRS, "ko", "overlap", 3.8, 0.0, confidence=-0.05, speaker="Speaker 2"))
        recovered = Transcribed(THEIRS, "ko", "bargein", 3.8, 0.0, confidence=-0.06, speaker="Speaker 2")
        got = await self.play(
            script,
            np.concatenate([silence, both, silence]),
            spoken=speech_chunk(ours, OURS),
            bargein_result=recovered,
        )
        finals = [f for f in got if isinstance(f, FinalOutput) and f.original == THEIRS]
        self.assertEqual(len(finals), 1)
        self.assertEqual(self.count("stity_echo_bargein_recovered_total"), 0)
        self.assertEqual(self.count("stity_echo_dropped_total"), 1)


class EchoSettingTests(unittest.IsolatedAsyncioTestCase):
    async def open_room(self, **tts):
        service = ConversationService.__new__(ConversationService)
        service.config = SimpleNamespace(tts=TtsSettings(**tts))
        service.speech = SimpleNamespace(matches_speakers=False)
        service._recorder, service._transcription_stage = None, None
        phone = Participant(id="p", inbox=Inbox(), lang="ko")
        room = Conversation("ROOM")
        room.add(phone)

        async def recognizer(*_):
            return ScriptedRecognizer({})

        with patch("app.services.conversation.conversation.build_processor", recognizer):
            await service.open_channel(room, phone)
        await room.transcription_worker.close()
        return room

    async def test_listens_for_its_own_voice_whenever_it_speaks(self):
        self.assertIsNone((await self.open_room(enabled=False)).echo)
        self.assertIsInstance((await self.open_room(enabled=True)).echo, RoomEcho)


if __name__ == "__main__":
    unittest.main()
