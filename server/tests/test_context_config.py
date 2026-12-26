import asyncio
import unittest

from core.components.registry import Transcribed, Translated

from app.models.conversation import Conversation, Inbox, Participant
from app.services.conversation.session import ConversationSession


class FakeService:
    async def sync_translation_workers(self, conversation):
        return []


class FakeWorker:
    def __init__(self):
        self.contexts = []

    def update_context(self, *, topic, glossary):
        self.contexts.append((topic, glossary))


def room_with_session():
    room = Conversation("ROOM")
    participant = Participant(id="p1", inbox=Inbox(), lang="ko", target_lang="en")
    room.add(participant)
    session = ConversationSession(FakeService(), participant)
    session.conversation = room
    return room, participant, session


class ContextConfigTests(unittest.TestCase):
    def delivered_after(self, **languages):
        room, participant, session = room_with_session()
        spoken = room.stamp(Transcribed("안녕하세요.", "ko", "dot", 1.0, 1.1), 0.0, 1.0)
        participant.delivery.accept(spoken)
        asyncio.run(session.configure(**languages))
        done = Translated("안녕하세요.", "Hello.", "ko", "en", "dot", 1.0, 1.1)
        return participant.delivery.accept(type(spoken)(spoken.segment, done, 0.0, 1.0))

    def test_config_without_languages_keeps_the_sentence_being_translated(self):
        finals = self.delivered_after(lang=None, target_lang=None, lang_map=None)
        self.assertEqual([f.translation for f in finals], ["Hello."])

    def test_topic_alone_leaves_the_glossary_to_the_pipeline(self):
        room, _, session = room_with_session()
        worker = room.translation_workers["en"] = FakeWorker()
        asyncio.run(session.set_context(topic="Demo"))
        asyncio.run(session.set_context(glossary=["Emma"]))
        asyncio.run(session.set_context(glossary=[]))
        self.assertEqual(worker.contexts, [("Demo", None), ("Demo", ("Emma",)), ("Demo", ())])


if __name__ == "__main__":
    unittest.main()
