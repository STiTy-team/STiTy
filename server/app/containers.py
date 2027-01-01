from dependency_injector import containers, providers

from app.config import load_config
from app.services.conversation import init_conversation_service
from app.services.health import HealthService
from app.services.recording import RecordingService
from app.services.speech import init_line_shortener, init_speech_service


class Container(containers.DeclarativeContainer):
    wiring_config = containers.WiringConfiguration(packages=["app.api"])

    server_config = providers.Singleton(load_config)
    health_service = providers.Singleton(HealthService, config=server_config)
    recording_service = providers.Singleton(RecordingService, config=server_config)

    speech_service = providers.Resource(init_speech_service, config=server_config)

    line_shortener = providers.Resource(init_line_shortener, config=server_config)

    conversation_service = providers.Resource(
        init_conversation_service,
        config=server_config,
        recorder=recording_service,
        speech=speech_service,
        shortener=line_shortener,
    )
