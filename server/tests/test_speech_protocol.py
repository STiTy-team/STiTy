import asyncio
import base64
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.api.v1.schema.conversation import SpeakMessage, SpeechMessage, client_message
from app.models.conversation import Conversation, Inbox, Participant, SpeechHurried
from app.services.conversation.session import ConversationSession

from app.services.speech import LineShortener

from server.tests.test_shortener import FakeForm
from server.tests.test_speech import SpeechTestCase

HAS_INJECTOR = importlib.util.find_spec("dependency_injector") is not None


@unittest.skipUnless(HAS_INJECTOR, "needs dependency_injector (in the server environment)")
class SpeechProtocolTests(SpeechTestCase):
    async def handler(self, service, form=None):
        from app.api.v1.endpoints.conversation import ConversationWebSocketConnectionHandler

        shortener = LineShortener(form)
        await shortener.start()
        self.addAsyncCleanup(shortener.close)
        conversations = SimpleNamespace(speech=service, shortener=shortener)
        handler = ConversationWebSocketConnectionHandler.__new__(ConversationWebSocketConnectionHandler)
        participant = Participant(id="p", inbox=Inbox(), lang="en")
        session = ConversationSession(conversations, participant)
        session.conversation = Conversation("ROOM")
        handler.service, handler.session, handler.recording = conversations, session, None
        handler.config = object()
        return handler

    async def test_messages_match_the_contract(self):
        service = await self.open()
        handler = await self.handler(service)
        handler.session.conversation.add(handler.session.participant)
        ask = '{"type":"speak","utteranceId":17,"text":"Hello.","language":"en","rate":1.15,"speaker":"Speaker 1"}'
        message = client_message.validate_json(ask)
        self.assertIsInstance(message, SpeakMessage)
        await handler.handle_message(message)
        with patch("app.api.v1.endpoints.conversation.describe", return_value={}):
            stream = handler.produce_message()
            sent = {}
            async with asyncio.timeout(3):
                async for out in stream:
                    sent[out.type] = out.encode()
                    if isinstance(out, SpeechMessage):
                        break
            await stream.aclose()
        self.assertIs(sent["ready"]["speech"], True)
        self.assertIs(sent["ready"]["shortens"], False)
        self.assertEqual(
            sent["speech"],
            {
                "type": "speech",
                "utteranceId": "17",
                "seq": 0,
                "last": True,
                "text": "Hello.",
                "sampleRate": 24000,
                "audio": base64.b64encode(b"Hello.").decode(),
            },
        )

    async def test_a_waiting_line_can_be_shortened(self):
        handler = await self.handler(await self.open(), FakeForm())
        handler.session.conversation.add(handler.session.participant)
        ask = '{"type":"shorten","lineId":3,"text":"A long line.","language":"ko"}'
        await handler.handle_message(client_message.validate_json(ask))
        sent = {}
        with patch("app.api.v1.endpoints.conversation.describe", return_value={}):
            stream = handler.produce_message()
            async with asyncio.timeout(3):
                async for out in stream:
                    sent[out.type] = out.encode()
                    if out.type == "shortened":
                        break
            await stream.aclose()
        self.assertIs(sent["ready"]["shortens"], True)
        self.assertEqual(sent["shortened"], {"type": "shortened", "lineId": "3", "text": "A lo"})

    async def test_a_phone_tells_what_it_played_faster(self):
        handler = await self.handler(await self.open())
        noted = []
        handler.session.conversation = SimpleNamespace(
            echo=SimpleNamespace(note_hurried=lambda hurried, listener: noted.append((hurried, listener)))
        )
        report = '{"type":"hurried","utteranceId":17,"seq":2,"step":480,"starts":[0,610],"end":1500}'
        await handler.handle_message(client_message.validate_json(report))
        self.assertEqual(
            noted, [(SpeechHurried("17", 2, 480, [0, 610], 1500), handler.session.participant.id)]
        )
        handler.session.conversation = SimpleNamespace(echo=None)
        await handler.handle_message(client_message.validate_json(report))
        for bad in ('"step":0', '"starts":[]', '"starts":[-1]'):
            with self.assertRaises(ValueError):
                client_message.validate_json(f'{{"type":"hurried","utteranceId":1,"seq":0,"step":1,"starts":[0],"end":1,{bad}}}')

    async def test_recording_keeps_the_length_of_speech_but_not_its_audio(self):
        handler = await self.handler(await self.open())
        recorded = []
        handler.recording = SimpleNamespace(message=lambda direction, message, facts=None: recorded.append(message))
        audio = base64.b64encode(bytes(24000)).decode()

        async def messages():
            yield SpeechMessage(utterance_id="1", seq=0, last=True, text="Hello.", sample_rate=24000, audio=audio)

        handler._messages = messages
        sent = [message async for message in handler.produce_message()]
        self.assertEqual(sent[0].audio, audio)
        self.assertNotIn("audioSeconds", sent[0].encode())
        self.assertEqual((recorded[0]["audio"], recorded[0]["audioSeconds"]), ("", 0.5))

    async def test_stop_message_and_leaving_drop_speech(self):
        service = await self.open()
        handler = await self.handler(service)
        inbox = handler.session.participant.inbox
        self.engine.gate.clear()
        self.ask(service, "p", inbox, 1)
        await handler.handle_message(client_message.validate_json('{"type":"stop_speaking"}'))
        self.assertEqual(service.stats()["speech_queue"], 0)
        self.ask(service, "p", inbox, 2)
        handler.session.conversation = None
        await handler.session.leave()
        self.assertEqual(service.stats()["speech_queue"], 0)
        self.engine.gate.set()
        self.assertIsNone(await inbox.get())


if __name__ == "__main__":
    unittest.main()
