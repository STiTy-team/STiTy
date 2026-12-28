import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from test_reconnect import Client, FakeSocket, ReconnectBase, until


class CapacityTests(ReconnectBase):
    max_open = 1

    async def standby(self) -> Client:
        from app.api.v1.endpoints.conversation import ConversationWebSocketConnectionHandler

        socket = FakeSocket()
        client = Client(
            ConversationWebSocketConnectionHandler(socket, self.service, self.config, None), socket
        )
        self.clients.append(client)
        await until(lambda: client.of("hello"))
        return client

    def active(self, client: Client) -> list[int]:
        return [m["active"] for m in client.of("capacity")]

    async def test_a_waiting_app_hears_when_the_server_fills_and_frees(self):
        waiting = await self.standby()
        await until(lambda: self.active(waiting) == [0])
        host = await self.connect()
        await until(lambda: self.active(waiting) == [0, 1])
        host.socket.push(type="stop")
        await until(lambda: self.active(waiting) == [0, 1, 0])
        self.assertEqual(self.active(host), [0])

    async def test_a_full_server_refuses_a_new_room_and_leaves_the_open_one_alone(self):
        host = await self.connect()
        refused = await self.connect()
        self.assertEqual(refused.socket.closed, (4429, "server_full"))
        self.assertEqual(refused.of("ready"), [])
        await asyncio.wait_for(refused.task, 3)
        host.socket.push_audio(6)
        await until(lambda: host.lines)
        self.assertEqual(len(self.service.conversations), 1)

    async def test_a_guest_can_join_a_full_server(self):
        host = await self.connect()
        guest = await self.guest_of(host)
        self.assertEqual(guest.people, [1, 2])

    async def test_a_held_room_counts_and_its_owner_can_come_back(self):
        host = await self.connect()
        await self.dropped(host)
        refused = await self.connect()
        self.assertEqual(refused.socket.closed, (4429, "server_full"))
        back = await self.come_back(host)
        self.assertTrue(back.ready["resumed"])

    async def test_a_room_opens_once_another_has_ended(self):
        host = await self.connect()
        host.socket.push(type="stop")
        await asyncio.wait_for(host.task, 3)
        self.assertIsNotNone((await self.connect()).ready)

    async def test_simultaneous_starts_do_not_pass_the_limit(self):
        clients = await asyncio.gather(*(self.connect() for _ in range(8)))
        self.assertEqual(sum(bool(c.of("ready")) for c in clients), 1)

    async def test_connections_that_leave_are_forgotten(self):
        waiting = await self.standby()
        await self.dropped(waiting)
        self.assertEqual(self.service._waiting, set())


class NoLimitTests(CapacityTests):
    max_open = None

    async def test_a_waiting_app_hears_when_the_server_fills_and_frees(self):
        waiting = await self.standby()
        await self.connect()
        await asyncio.sleep(0.05)
        self.assertEqual(self.active(waiting), [])

    async def test_a_full_server_refuses_a_new_room_and_leaves_the_open_one_alone(self):
        for _ in range(5):
            self.assertIsNotNone((await self.connect()).ready)

    async def test_a_held_room_counts_and_its_owner_can_come_back(self):
        await self.dropped(await self.connect())
        self.assertIsNotNone((await self.connect()).ready)

    async def test_simultaneous_starts_do_not_pass_the_limit(self):
        clients = await asyncio.gather(*(self.connect() for _ in range(8)))
        self.assertTrue(all(c.of("ready") for c in clients))


del ReconnectBase
