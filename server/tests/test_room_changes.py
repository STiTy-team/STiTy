import asyncio
import random
from unittest.mock import patch

from test_reconnect import ReconnectBase, until

from app.services.conversation import conversation as service_module
from app.services.conversation import workers


class RoomChangeTests(ReconnectBase):
    async def test_only_the_host_changes_topic_and_terms(self):
        host = await self.connect(topic="Bread", glossary=["rye"])
        guest = await self.guest_of(host, topic="Lies")
        room = self.room(host)
        self.assertEqual(room.topic, "Bread")
        guest.socket.push(type="config", topic="Lies", glossary=["lie"])
        guest.socket.push(type="ping")
        await until(lambda: guest.of("pong"))
        self.assertEqual((room.topic, room.glossary), ("Bread", ("rye",)))
        host.socket.push(type="config", topic="Cake")
        await until(lambda: room.topic == "Cake")

    async def test_releasing_the_talk_button_ends_the_line(self):
        host = await self.connect()
        self.assertTrue(host.ready["endsLines"])
        host.socket.push_audio(2)
        await until(lambda: len(host.of("partial")) >= 2)
        host.socket.push(type="end_line")
        await until(lambda: host.lines)
        self.assertTrue(host.lines[0].startswith("word1 word2"))

    async def test_no_line_is_lost_when_languages_change(self):
        build = service_module.build_processor

        async def slow(*args):
            await asyncio.sleep(0.05)
            return await build(*args)

        pick = random.Random(3)
        with patch.object(service_module, "build_processor", slow):
            host = await self.connect(lateTranslations=False)
            guest = await self.guest_of(host)
            for target in [pick.choice(["en", "ja", "fr", "de"]) for _ in range(25)]:
                host.socket.push_audio(pick.randrange(1, 7))
                guest.socket.push(type="config", targetLang=target)
                await asyncio.sleep(pick.random() * 0.06)
            host.socket.push_audio(12)
            await until(lambda: len(host.lines) >= 12, 10)
            await until(lambda: guest.lines == host.lines, 5)

    async def test_lines_keep_their_order_when_speech_goes_on_while_the_last_line_finishes(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        host.socket.push_audio(2)
        await until(lambda: len(host.of("partial")) >= 2)
        publish, room = workers.TranscriptionWorker._publish, self.room(host)
        first = room.transcription_worker

        async def slow(worker, records, heard_from):
            if worker is first:
                await asyncio.sleep(0.2)
            await publish(worker, records, heard_from)

        with patch.object(workers.TranscriptionWorker, "_publish", slow):
            host.socket.push(type="finish")
            await until(lambda: room.transcription_worker is None)
            guest.socket.push_audio(5)
            await until(lambda: len(host.lines) >= 2)
        self.assertEqual([len(line.split()) for line in host.lines], [2, 5])

    async def test_the_longest_present_guest_takes_over_from_a_host_who_stays_away(self):
        host = await self.connect()
        first, second = await self.guest_of(host), await self.guest_of(host)
        with patch.object(self.config.resume, "hold_sec", 0.1):
            await self.dropped(host)
            await until(lambda: first.people == [2, 3])
        self.assertEqual(first.of("room")[-1]["hostId"], first.ready["participantId"])
        first.socket.push(type="set_all_mics", canSpeak=False)
        await until(lambda: not second.of("room")[-1]["participants"][1]["canSpeak"])
        self.assertIsNone(second.socket.closed)

    async def test_a_host_who_ends_the_room_still_ends_it_for_everyone(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        host.socket.push(type="stop")
        await asyncio.wait_for(guest.task, 3)
        self.assertEqual(guest.socket.closed, (4410, "room_ended"))
