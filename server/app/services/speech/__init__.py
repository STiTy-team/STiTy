from collections.abc import AsyncIterator

from app.config import ServerConfig
from app.services.speech.service import SpeechService
from app.services.speech.shortener import LineShortener, spoken_form
from app.services.speech.voices import RoomVoices

__all__ = ["LineShortener", "RoomVoices", "SpeechService", "init_line_shortener", "init_speech_service"]


async def init_speech_service(config: ServerConfig) -> AsyncIterator[SpeechService]:
    service = SpeechService(config.tts)
    await service.start()
    yield service
    await service.close()


async def init_line_shortener(config: ServerConfig) -> AsyncIterator[LineShortener]:
    shortener = LineShortener(spoken_form(config))
    await shortener.start()
    yield shortener
    await shortener.close()
