import importlib.util
import unittest
from types import SimpleNamespace

from core.components.registry import Transcribed

from app.api.v1.schema.conversation import client_message
from app.models.conversation import Conversation, Inbox, Participant
from app.services.conversation.conversation import ConversationService
from app.services.conversation.session import ConversationSession
from app.services.copilot import CopilotCollector

HAS_INJECTOR = importlib.util.find_spec("dependency_injector") is not None


def config(names: str) -> object:
    return client_message.validate_json(f'{{"type":"config","speakerNames":{names}}}')


class SpeakerNamesMessageTests(unittest.TestCase):
    def test_names_are_cleaned_and_limited(self):
        names = config('{" Speaker  1 ":" Kim \\n Minji ","Speaker 2":" ","":"X"}').speaker_names
        self.assertEqual(names, {"Speaker 1": "Kim Minji"})
        many = "{" + ",".join(f'"Speaker {i}":"{"n" * 60}"' for i in range(40)) + "}"
        names = config(many).speaker_names
        self.assertEqual((len(names), len(names["Speaker 0"])), (32, 48))

    def test_a_message_without_usable_names_changes_nothing(self):
        for text in ('{"type":"config"}', '{"type":"start","speakerNames":["Minji"]}'):
            self.assertIsNone(client_message.validate_json(text).speaker_names)


class SpeakerNamesInNotesTests(unittest.TestCase):
    def setUp(self):
        self.room = Conversation("ROOM", copilot=CopilotCollector())
        self.sessions = {}
        for participant_id in ("host", "guest"):
            participant = Participant(id=participant_id, inbox=Inbox(), lang="ko", target_lang="en")
            self.room.add(participant)
            self.sessions[participant_id] = ConversationSession(SimpleNamespace(), participant)
        for speaker, text in (("Speaker 1", "제가 보내드릴게요."), ("Speaker 3", "좋아요.")):
            record = Transcribed(text, "ko", "dot", 1.0, 1.1, speaker=speaker)
            self.room.copilot.observe(self.room.stamp(record, 0.0, 1.0), "en")
        self.service = ConversationService.__new__(ConversationService)
        self.service.conversations = {"ROOM": self.room}

    def notes(self, participant_id):
        return self.service.notes("ROOM", participant_id, "en")

    def test_naming_and_renaming_reach_lines_already_noted(self):
        self.assertIn("**S1**", self.notes("host").export_markdown())
        for name in ("Minji", "Minsu"):
            self.sessions["host"].set_speaker_names({"Speaker 1": name})
            self.sessions["host"].set_speaker_names(None)
            exported = self.notes("host").export_json()
            self.assertEqual(exported["transcript"][0]["speaker_display"], name)
            self.assertEqual(exported["summary"]["action_items"][0]["speaker"], name)
            self.assertIn(f"**{name}**", self.notes("host").export_markdown())
        self.sessions["host"].set_speaker_names({})
        self.assertNotIn("Minsu", self.notes("host").export_markdown())

    def test_two_labels_with_one_name_count_as_one_person(self):
        self.sessions["host"].set_speaker_names({"Speaker 1": "Minji", "Speaker 3": "Minji"})
        self.assertEqual(self.notes("host").summary()["speakers"], {"Minji": 2})

    def test_names_stay_with_the_person_who_gave_them(self):
        self.sessions["host"].set_speaker_names({"Speaker 1": "Minji"})
        self.sessions["guest"].set_speaker_names({"Speaker 1": "My boss"})
        self.assertIn("Minji", self.notes("host").export_markdown())
        guest = self.notes("guest").export_markdown()
        self.assertIn("My boss", guest)
        self.assertNotIn("Minji", guest)
        self.assertNotIn("Minji", repr(self.room.participants["host"]))


@unittest.skipUnless(HAS_INJECTOR, "needs dependency_injector (in the server environment)")
class SpeakerNamesInRecordingsTests(unittest.IsolatedAsyncioTestCase):
    async def test_names_never_reach_the_debug_recording(self):
        from app.api.v1.endpoints.conversation import ConversationWebSocketConnectionHandler

        room = Conversation("ROOM")
        participant = Participant(id="p", inbox=Inbox(), lang="ko", target_lang="en")
        room.add(participant)

        async def start(*_):
            pass

        service = SimpleNamespace(start_translators=start)
        handler = ConversationWebSocketConnectionHandler.__new__(ConversationWebSocketConnectionHandler)
        handler.session = ConversationSession(service, participant)
        handler.session.conversation = room
        recorded = []
        handler.recording = SimpleNamespace(message=lambda _, message, facts=None: recorded.append(message))
        for text in (
            '{"type":"config","speakerNames":{"Speaker 1":"Minji"},"glossary":["Minji","Euljiro"]}',
            '{"type":"config","glossary":["Minji","Euljiro","Lease"]}',
        ):
            await handler.handle_message(client_message.validate_json(text))
        self.assertEqual(participant.speaker_names, {"Speaker 1": "Minji"})
        self.assertEqual(room.glossary, ("Minji", "Euljiro", "Lease"))
        self.assertNotIn("Minji", str(recorded))
        self.assertEqual(recorded[1]["glossary"], ["Euljiro", "Lease"])


if __name__ == "__main__":
    unittest.main()
