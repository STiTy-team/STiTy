import asyncio
import importlib.util
import json
import logging
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from starlette.websockets import WebSocketDisconnect, WebSocketState

from core import config as core_config

from app.api.v1.schema.conversation import client_message
from app.config import (
    CopilotSettings,
    RecordingSettings,
    ResumeSettings,
    RoomSettings,
    ServerConfig,
    ServerSettings,
)
from app.models.conversation import Conversation
from app.services.conversation import ConversationService, workers
from app.services.conversation.seats import Seats

HAS_INJECTOR = importlib.util.find_spec("dependency_injector") is not None
CHUNK = b"\1\0" * 3200


class FakeSocket:
    client = None

    def __init__(self):
        self.client_state = WebSocketState.CONNECTED
        self.sent: list[dict] = []
        self.closed: tuple[int, str] | None = None
        self.stuck = False
        self._frames: asyncio.Queue = asyncio.Queue()

    async def accept(self):
        pass

    async def receive(self):
        frame = await self._frames.get()
        if frame["type"] == "websocket.disconnect":
            self.client_state = WebSocketState.DISCONNECTED
        return frame

    async def send_text(self, text):
        if self.stuck:
            await asyncio.Event().wait()
        if self.client_state != WebSocketState.CONNECTED:
            raise WebSocketDisconnect(1006)
        self.sent.append(json.loads(text))

    async def close(self, code, reason=""):
        self.closed = (code, reason)
        self.client_state = WebSocketState.DISCONNECTED
        self._frames.put_nowait({"type": "websocket.disconnect"})

    def push(self, **message):
        self._frames.put_nowait({"type": "websocket.receive", "text": json.dumps(message)})

    def push_audio(self, chunks=1):
        for _ in range(chunks):
            self._frames.put_nowait({"type": "websocket.receive", "bytes": CHUNK})

    def drop(self):
        self._frames.put_nowait({"type": "websocket.disconnect"})


class Client:
    def __init__(self, handler, socket):
        self.handler = handler
        self.socket = socket
        self.task = asyncio.create_task(handler.run())

    def of(self, kind):
        return [m for m in self.socket.sent if m["type"] == kind]

    @property
    def ready(self):
        return self.of("ready")[-1]

    @property
    def lines(self):
        return [m["original"] for m in self.of("final")]

    @property
    def people(self):
        return [p["number"] for p in self.of("room")[-1]["participants"]]


async def until(condition, sec=3.0):
    deadline = asyncio.get_running_loop().time() + sec
    while not condition():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("timed out waiting")
        await asyncio.sleep(0.005)


@unittest.skipUnless(HAS_INJECTOR, "needs dependency_injector (in the server environment)")
class ReconnectBase(unittest.IsolatedAsyncioTestCase):
    hold_sec = 30.0
    max_open: int | None = None

    async def asyncSetUp(self):
        logging.disable(logging.ERROR)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.config = ServerConfig(
            server=ServerSettings(),
            recording=RecordingSettings(),
            copilot=CopilotSettings(enabled=True),
            resume=ResumeSettings(hold_sec=self.hold_sec),
            rooms=RoomSettings(max_open=self.max_open),
            pipeline_name="mock",
            stity=core_config.load_pipeline("mock"),
        )
        self.service = ConversationService(self.config)
        self.clients: list[Client] = []

    async def asyncTearDown(self):
        await self.service.close_all()
        for client in self.clients:
            client.socket.drop()
        await asyncio.wait_for(asyncio.gather(*(c.task for c in self.clients)), 5)

    async def connect(self, *, wait=True, recorder=None, **start) -> Client:
        from app.api.v1.endpoints.conversation import ConversationWebSocketConnectionHandler

        socket = FakeSocket()
        handler = ConversationWebSocketConnectionHandler(
            socket, self.service, self.config, recorder
        )
        client = Client(handler, socket)
        self.clients.append(client)
        socket.push(
            **{"type": "start", "lang": "ko", "targetLang": "en", "resumable": True, **start}
        )
        if wait:
            await until(lambda: client.of("ready") or socket.closed)
        return client

    async def come_back(self, client: Client, **start) -> Client:
        return await self.connect(
            conversationId=client.ready["conversationId"],
            resumeToken=client.ready["resumeToken"],
            received=len(client.of("final")),
            **start,
        )

    async def guest_of(self, host: Client, **start) -> Client:
        return await self.connect(
            conversationId=host.ready["conversationId"], join=True, **start
        )

    def room(self, client: Client) -> Conversation:
        return self.service.conversations[client.ready["conversationId"]]

    async def dropped(self, client: Client) -> None:
        client.socket.drop()
        await asyncio.wait_for(client.task, 3)


class ReconnectTests(ReconnectBase):
    async def test_coming_back_while_the_old_connection_still_looks_alive(self):
        host = await self.connect(speakerNames={"Speaker 1": "Minji"})
        host.socket.push_audio(3)
        await until(lambda: host.of("partial"))
        room, worker = self.room(host), self.room(host).transcription_worker
        back = await self.come_back(host)
        self.assertTrue(back.ready["resumed"])
        self.assertEqual(back.ready["participantId"], host.ready["participantId"])
        self.assertEqual(back.people, [1])
        self.assertEqual(back.of("room")[-1]["hostId"], back.ready["participantId"])
        await asyncio.wait_for(host.task, 3)
        self.assertEqual(host.socket.closed, (4409, "session_replaced"))
        self.assertIs(self.room(back), room)
        self.assertIs(room.transcription_worker, worker)
        names = room.participants[back.ready["participantId"]].speaker_names
        self.assertEqual(names, {"Speaker 1": "Minji"})
        back.socket.push_audio(5)
        await until(lambda: back.lines)
        self.assertIsNone(back.socket.closed)

    async def test_it_learns_how_much_of_its_sound_arrived(self):
        host = await self.connect()
        self.assertEqual(host.ready["audioReceived"], 0)
        host.socket.push_audio(3)
        await until(lambda: host.of("partial"))
        arrived = self.room(host).participants[host.ready["participantId"]].audio_received
        self.assertGreater(arrived, 0)
        await self.dropped(host)
        back = await self.come_back(host)
        self.assertEqual(back.ready["audioReceived"], arrived)
        back.socket.push_audio(3)
        await until(lambda: back.of("partial"))
        again = await self.come_back(back)
        self.assertEqual(again.ready["audioReceived"], 2 * arrived)

    async def test_an_old_connection_stuck_sending_does_not_hold_the_seat(self):
        host = await self.connect()
        host.socket.stuck = True
        host.socket.push_audio(5)
        await asyncio.sleep(0.05)
        back = await self.come_back(host)
        self.assertTrue(back.ready["resumed"])
        await until(lambda: back.lines)
        await asyncio.wait_for(host.task, 3)

    async def test_a_host_who_drops_keeps_the_room_for_the_guest(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        host.socket.push_audio(1)
        await until(lambda: host.of("partial"))
        worker = self.room(host).transcription_worker
        await self.dropped(host)
        self.assertIsNone(guest.socket.closed)
        guest.socket.push_audio(6)
        await until(lambda: guest.lines)
        back = await self.come_back(host)
        await until(lambda: len(back.lines) == len(guest.lines))
        self.assertEqual(back.lines, guest.lines)
        self.assertEqual(back.people, [1, 2])
        self.assertIs(self.room(back).transcription_worker, worker)
        back.socket.push(type="set_all_mics", canSpeak=False)
        await until(lambda: not guest.of("room")[-1]["participants"][1]["canSpeak"])

    async def test_a_guest_reconnects_as_the_same_person(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        host.socket.push(
            type="set_mic", participantId=guest.ready["participantId"], canSpeak=False
        )
        await until(lambda: not guest.of("room")[-1]["participants"][1]["canSpeak"])
        await self.dropped(guest)
        back = await self.come_back(guest, join=True)
        self.assertEqual(back.people, [1, 2])
        self.assertEqual(back.of("room")[-1]["hostId"], host.ready["participantId"])
        self.assertFalse(back.of("room")[-1]["participants"][1]["canSpeak"])
        self.assertIsNone(host.socket.closed)

    async def test_lines_sent_into_a_dead_connection_are_sent_again_once(self):
        host = await self.connect()
        host.socket.push_audio(15)
        await until(lambda: len(host.lines) == 3)
        back = await self.connect(
            conversationId=host.ready["conversationId"],
            resumeToken=host.ready["resumeToken"],
            received=1,
        )
        await until(lambda: len(back.lines) >= 2)
        self.assertEqual(back.lines[:2], host.lines[1:])
        await asyncio.sleep(0.1)
        seen = [*host.lines, *back.lines[2:]]
        again = await self.connect(
            conversationId=host.ready["conversationId"],
            resumeToken=host.ready["resumeToken"],
            received=len(seen),
        )
        await until(lambda: again.lines)
        self.assertEqual(set(seen) & set(again.lines), set())

    async def test_a_line_cut_off_halfway_is_finished_during_the_gap(self):
        host = await self.connect()
        host.socket.push_audio(2)
        await until(lambda: len(host.of("partial")) >= 2)
        await self.dropped(host)
        await until(lambda: len(self.room(host).participants[host.ready["participantId"]].inbox))
        back = await self.come_back(host)
        await until(lambda: back.lines)
        self.assertTrue(back.lines[0].startswith("word1 word2"))

    async def test_speech_still_waiting_when_the_only_person_drops_is_kept(self):
        host = await self.connect()
        host.socket.push_audio()
        await until(lambda: self.room(host).transcription_worker is not None)
        processor, gate = self.room(host).transcription_worker._processor, asyncio.Event()
        process = processor.process

        async def stuck(chunk):
            await gate.wait()
            return await process(chunk)

        with patch.object(processor, "process", stuck):
            host.socket.push_audio(12)
            await until(lambda: self.room(host).audio.waiting_seconds > 1)
            await self.dropped(host)
            self.assertGreater(self.room(host).audio.waiting_seconds, 2)
            gate.set()
            back = await self.come_back(host)
            await until(lambda: len(back.lines) >= 2)

    async def test_a_late_translation_fills_its_line_after_a_reconnect(self):
        gate = asyncio.Event()
        translate = workers.TranslationWorker._translate

        async def slow(worker, event):
            await gate.wait()
            await translate(worker, event)

        with (
            patch.object(workers.TranslationWorker, "_translate", slow),
            patch.object(workers, "TRANSLATION_LATE_SEC", 0.02),
        ):
            host = await self.connect(lateTranslations=True)
            host.socket.push_audio(6)
            await until(lambda: host.of("final"))
            waiting = host.of("final")[0]
            self.assertTrue(waiting["pending"])
            await self.dropped(host)
            back = await self.come_back(host, lateTranslations=True)
            participant = self.room(back).participants[back.ready["participantId"]]
            self.assertTrue(participant.takes_late_translations)
            gate.set()

            def filled():
                return [
                    m
                    for m in back.of("final")
                    if m["segmentId"] == waiting["segmentId"] and m["translation"]
                ]

            await until(filled)
            self.assertEqual(len(filled()), 1)
            self.assertNotIn("pending", {k for k, v in filled()[0].items() if v})

    async def test_silence_is_not_added_while_someone_else_talks(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        host.socket.push_audio(1)
        guest.socket.push_audio(1)
        await until(lambda: guest.of("partial"))
        room = self.room(host)
        before = room.audio.seconds
        await self.dropped(host)
        await asyncio.sleep(0.3)
        self.assertLessEqual(room.audio.seconds, before + 0.21)

    async def test_two_devices_racing_with_one_token_leave_one_person(self):
        host = await self.connect()
        first, second = await asyncio.gather(self.come_back(host), self.come_back(host))
        await until(lambda: first.socket.closed or second.socket.closed)
        closed = [c for c in (first, second) if c.socket.closed]
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0].socket.closed, (4409, "session_replaced"))
        winner = second if closed[0] is first else first
        self.assertEqual(winner.people, [1])
        self.assertEqual(len(self.room(winner).participants), 1)
        winner.socket.push_audio(5)
        await until(lambda: winner.lines)

    async def test_a_wrong_token_only_joins_like_anyone_with_the_code(self):
        host = await self.connect()
        for token in ("nonsense", host.ready["participantId"], "x" * 5000, 7, None):
            with self.subTest(token=str(token)[:20]):
                other = await self.connect(
                    conversationId=host.ready["conversationId"], join=True, resumeToken=token
                )
                self.assertFalse(other.ready["resumed"])
                self.assertNotEqual(other.ready["participantId"], host.ready["participantId"])
                self.assertEqual(other.of("room")[-1]["hostId"], host.ready["participantId"])
                other.socket.push(type="stop")
                await asyncio.wait_for(other.task, 3)
        self.assertIsNone(host.socket.closed)

    async def test_a_token_works_only_for_its_own_room(self):
        host, other = await self.connect(), await self.connect()
        guest = await self.connect(
            conversationId=other.ready["conversationId"],
            join=True,
            resumeToken=host.ready["resumeToken"],
        )
        self.assertFalse(guest.ready["resumed"])
        self.assertIsNone(host.socket.closed)

    async def test_end_closes_at_once(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        host.socket.push(type="stop")
        await asyncio.wait_for(guest.task, 3)
        self.assertEqual(guest.socket.closed, (4410, "room_ended"))
        self.assertEqual(self.service.conversations, {})

    async def test_end_during_a_reconnect_closes_at_once(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        await self.dropped(host)
        back = await self.come_back(host, join=True)
        back.socket.push(type="stop")
        await asyncio.wait_for(guest.task, 3)
        self.assertEqual(guest.socket.closed, (4410, "room_ended"))
        self.assertEqual(self.service.conversations, {})

    async def test_someone_away_when_the_room_ends_is_told_so(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        await self.dropped(guest)
        host.socket.push(type="stop")
        await asyncio.wait_for(host.task, 3)
        back = await self.come_back(guest)
        self.assertEqual(back.socket.closed, (4410, "room_ended"))
        self.assertEqual(self.service.conversations, {})

    async def test_someone_removed_does_not_slip_back_in(self):
        host = await self.connect()
        for away in (True, False):
            with self.subTest(away=away):
                guest = await self.guest_of(host)
                if away:
                    await self.dropped(guest)
                host.socket.push(
                    type="remove_participant", participantId=guest.ready["participantId"]
                )
                await until(lambda: host.people == [1])
                back = await self.come_back(guest)
                self.assertEqual(back.socket.closed, (4403, "removed_from_room"))
                self.assertEqual(host.people, [1])

    async def test_starting_again_while_the_old_connection_is_stopping_gets_a_new_room(self):
        host = await self.connect()
        held = asyncio.Event()
        room = self.room(host)
        settle = room.settle_translations

        async def slow():
            await held.wait()
            await settle()

        room.settle_translations = slow
        host.socket.push(type="stop")
        await until(lambda: host.handler.session.seat.leaving)
        back = await self.come_back(host)
        self.assertFalse(back.ready["resumed"])
        self.assertEqual(back.people, [1])
        self.assertEqual(back.ready["conversationId"], host.ready["conversationId"])
        held.set()
        await asyncio.wait_for(host.task, 3)
        self.assertIsNone(back.socket.closed)
        self.assertIsNot(self.room(back), room)

    async def test_an_app_that_cannot_resume_gets_no_token_and_leaves_at_once(self):
        host = await self.connect(resumable=False)
        guest = await self.guest_of(host, resumable=False)
        self.assertIsNone(host.ready["resumeToken"])
        await self.dropped(host)
        await asyncio.wait_for(guest.task, 3)
        self.assertEqual(guest.socket.closed, (4410, "room_ended"))

    async def test_languages_changed_while_away_apply(self):
        host = await self.connect()
        await self.dropped(host)
        back = await self.come_back(host, targetLang="ja")
        self.assertTrue(back.ready["resumed"])
        self.assertEqual(set(self.room(back).translation_workers), {"ko", "ja"})

    async def test_pings_are_answered_even_while_a_message_is_being_handled(self):
        host = await self.connect()
        async with self.room(host).lock:
            host.socket.push(type="set_all_mics", canSpeak=True)
            host.socket.push(type="ping")
            await until(lambda: host.of("pong"))

    async def test_finishing_a_recording_does_not_hold_up_other_rooms(self):
        other = await self.connect()
        finishing, finish = threading.Event(), threading.Event()

        def close():
            finishing.set()
            finish.wait(1)

        recorder = SimpleNamespace(
            open=lambda *_: SimpleNamespace(
                message=lambda *_: None, audio=lambda _: None, close=close
            ),
            for_room=lambda _: None,
        )
        host = await self.connect(recorder=recorder, recording=True)
        host.socket.push(type="stop")
        await until(finishing.is_set)
        other.socket.push(type="ping")
        await until(lambda: other.of("pong"), 0.5)
        self.assertFalse(host.task.done())
        finish.set()
        await asyncio.wait_for(host.task, 3)

    async def test_the_token_reaches_no_recording_log_or_other_person(self):
        recorded, logged = [], []
        recorder = SimpleNamespace(
            open=lambda *_: SimpleNamespace(
                message=lambda _, m, facts=None: recorded.append(m), audio=lambda _: None, close=lambda: None
            ),
            for_room=lambda _: None,
        )
        logging.disable(logging.NOTSET)
        catcher = logging.Handler()
        catcher.emit = lambda record: logged.append(catcher.format(record))
        root = logging.getLogger()
        level = root.level
        root.addHandler(catcher)
        root.setLevel(logging.DEBUG)
        try:
            host = await self.connect(recorder=recorder, recording=True)
            guest = await self.guest_of(host)
            await self.dropped(host)
            back = await self.come_back(host, recorder=recorder, recording=True)
            bad = await self.come_back(host, langMap=5)
            await until(lambda: bad.socket.closed)
        finally:
            root.removeHandler(catcher)
            root.setLevel(level)
        token = host.ready["resumeToken"]
        self.assertGreaterEqual(len(token), 43)
        self.assertTrue(back.ready["recording"])
        self.assertTrue([m for m in recorded if m["type"] == "ready"])
        self.assertNotIn(token, str(recorded))
        self.assertNotIn(token, str(logged))
        self.assertNotIn(token, str(guest.socket.sent))
        self.assertNotIn(token, str(vars(self.service._seats)))
        self.assertNotIn(
            token, repr(client_message.validate_python({"type": "start", "resumeToken": token}))
        )


class HoldRunsOutTests(ReconnectBase):
    hold_sec = 0.2

    async def test_the_room_ends_when_nobody_comes_back(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        await self.dropped(host)
        await self.dropped(guest)
        await until(lambda: not self.service.conversations)

    async def test_a_guest_who_never_returns_leaves_the_room_open(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        await self.dropped(guest)
        await until(lambda: host.people == [1])
        self.assertIsNone(host.socket.closed)

    async def test_an_expired_token_starts_a_new_room(self):
        host = await self.connect()
        await self.dropped(host)
        await until(lambda: not self.service.conversations)
        back = await self.come_back(host)
        self.assertFalse(back.ready["resumed"])
        self.assertNotEqual(back.ready["resumeToken"], host.ready["resumeToken"])

    async def test_coming_back_stops_the_countdown(self):
        host = await self.connect()
        await self.dropped(host)
        back = await self.come_back(host)
        await asyncio.sleep(0.4)
        self.assertIsNone(back.socket.closed)
        self.assertEqual(len(self.service.conversations), 1)

    async def test_nothing_is_left_after_the_wait(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        host.socket.push_audio(2)
        await until(lambda: host.of("partial"))
        room = self.room(host)
        await self.dropped(host)
        await self.dropped(guest)
        await until(lambda: not self.service.conversations)
        await until(lambda: not len(self.service._seats) and not self.service._tasks)
        self.assertIsNone(room.transcription_worker)
        self.assertEqual(room.translation_workers, {})
        self.assertEqual(self.service._seats._timers, {})
        self.assertEqual(self.service._seats._keys, {})


class SeatTests(unittest.TestCase):
    def test_a_token_is_random_and_only_its_digest_is_kept(self):
        seats = Seats()
        people = [SimpleNamespace(id=str(i)) for i in range(100)]
        tokens = {seats.issue(None, person, None)[1] for person in people}
        self.assertEqual(len(tokens), 100)
        self.assertFalse(tokens & set(seats._seats))


if __name__ == "__main__":
    unittest.main()
