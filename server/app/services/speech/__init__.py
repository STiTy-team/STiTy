from collections.abc import AsyncIterator

from app.config import ServerConfig
from app.services.speech.service import SpeechService
from app.services.speech.voices import RoomVoices

__all__ = ["RoomVoices", "SpeechService", "init_speech_service"]


async def init_speech_service(config: ServerConfig) -> AsyncIterator[SpeechService]:
    service = SpeechService(config.tts)
    await service.start()
    yield service
    await service.close()
