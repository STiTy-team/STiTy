import socket
import sys

from core import pipeline
from core.components.needs import Level, Missing
from core.components.tts import client as tts

from app.config import ServerConfig, ServerSettings


def missing(config: ServerConfig) -> list[Missing]:
    found = pipeline.needs(config.stity) + _speech(config) + _address(config.server)
    return sorted(found, key=lambda m: list(Level).index(m.level))


def _speech(config: ServerConfig) -> list[Missing]:
    if not config.tts.enabled:
        return []
    found = tts.needs(mode=config.tts.mode, python_bin=config.tts.python_bin)
    recognizer = config.stity.resolved["parts"].get("transcription", {}).get("kwargs", {})
    if config.tts.match_speaker and not recognizer.get("speaker_diarization"):
        found.append(
            Missing(
                Level.WARN,
                "STITY_TTS__MATCH_SPEAKER is on, but this pipeline does not label speakers. "
                "Every line would be spoken in the default voice.",
                "use a pipeline with speaker_diarization, or turn MATCH_SPEAKER off",
            )
        )
    return found


def _address(server: ServerSettings) -> list[Missing]:
    try:
        family, kind, protocol, _, address = socket.getaddrinfo(
            server.host, server.port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )[0]
        with socket.socket(family, kind, protocol) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(address)
    except OSError as e:
        return [
            Missing(
                Level.STOP,
                f"The server cannot listen on {server.host}:{server.port} ({e.strerror or e}).",
                "stop what is using the port, or choose another: `make server PORT=<number>`",
            )
        ]
    return []


def report(pipeline_name: str, found: list[Missing]) -> None:
    print(f"Startup check for {pipeline_name}", file=sys.stderr)
    for m in found:
        print(f"  {m.level}  {m.what}\n        Fix: {m.fix}", file=sys.stderr)


def stops(found: list[Missing]) -> int:
    return sum(m.level is Level.STOP for m in found)
