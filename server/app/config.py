import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from core import config as core_config
from core.config import PipelineConfig
from core.utils.config import ConfigBody
from core.utils.paths import get_project_root

CONFIG_DIR = get_project_root() / "server" / "configs"
BASE_FILE = CONFIG_DIR / "application.yml"
LOCAL_OVERLAY = CONFIG_DIR / "application.local.yml"


class CorsSettings(BaseModel):
    allow_origins: list[str] = ["http://localhost:8081"]
    allow_origin_regex: str | None = None
    allow_methods: list[str] = ["*"]
    allow_headers: list[str] = ["*"]


class ServerSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    cors: CorsSettings = CorsSettings()


class RecordingSettings(BaseModel):
    allowed: bool = False
    dir: Path = get_project_root() / "server" / "logs" / "recordings"


class CopilotSettings(BaseModel):
    enabled: bool = False


class AudioHintSettings(BaseModel):
    enabled: bool = False


class TtsSettings(BaseModel):
    enabled: bool = False
    mode: Literal["supertonic", "openvoice"] = "supertonic"
    match_speaker: bool = False
    steps: int = Field(default=3, ge=2, le=10)
    threads: int | None = Field(default=None, ge=1)
    slow_cores_only: bool = False
    drop_echo: bool = False
    recover_echo_bargein: bool = False
    shorten_waiting_lines: bool = False
    max_queue: int = Field(default=8, ge=1)
    max_wait_ms: int = Field(default=1500, ge=0)
    timeout_sec: float = Field(default=8.0, gt=0)
    start_timeout_sec: float = Field(default=60.0, gt=0)
    python_bin: Path | None = None


class ResumeSettings(BaseModel):
    hold_sec: float = Field(default=45.0, ge=0)


class RoomSettings(BaseModel):
    max_open: int | None = Field(default=None, ge=1)


class StitySettings(BaseModel):
    pipeline: str


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STITY_", env_nested_delimiter="__")

    server: ServerSettings = ServerSettings()
    recording: RecordingSettings = RecordingSettings()
    copilot: CopilotSettings = CopilotSettings()
    audio_hints: AudioHintSettings = AudioHintSettings()
    tts: TtsSettings = TtsSettings()
    resume: ResumeSettings = ResumeSettings()
    rooms: RoomSettings = RoomSettings()
    stity: StitySettings

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        **_: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        profile = os.environ.get("STITY_PROFILE", "").strip()
        candidates = [CONFIG_DIR / "application.yml"]
        if profile:
            if not re.fullmatch(r"[a-z0-9_-]+", profile):
                raise ValueError(f"Invalid STITY_PROFILE={profile!r}")
            profile_file = (CONFIG_DIR / f"production.{profile}.yml").resolve()
            if profile_file.parent != CONFIG_DIR.resolve() or not profile_file.is_file():
                known = sorted(f.name.split(".")[1] for f in CONFIG_DIR.glob("production.*.yml"))
                raise ValueError(f"Unknown STITY_PROFILE={profile!r} (available: {known})")
            candidates.append(profile_file)
        candidates.append(CONFIG_DIR / "application.local.yml")
        files = [f for f in candidates if f.is_file()]

        yaml = YamlConfigSettingsSource(
            settings_cls,
            yaml_file=files,
            deep_merge=True,
        )

        return init_settings, env_settings, yaml


class ServerConfig(ConfigBody):
    server: ServerSettings
    recording: RecordingSettings
    copilot: CopilotSettings = CopilotSettings()
    audio_hints: AudioHintSettings = AudioHintSettings()
    tts: TtsSettings = TtsSettings()
    resume: ResumeSettings = ResumeSettings()
    rooms: RoomSettings = RoomSettings()
    pipeline_name: str
    stity: PipelineConfig


def load_config() -> ServerConfig:
    settings = AppSettings()
    return ServerConfig.parse(
        {
            "server": settings.server.model_dump(),
            "recording": settings.recording.model_dump(),
            "copilot": settings.copilot.model_dump(),
            "audio_hints": settings.audio_hints.model_dump(),
            "tts": settings.tts.model_dump(),
            "resume": settings.resume.model_dump(),
            "rooms": settings.rooms.model_dump(),
            "pipeline_name": settings.stity.pipeline,
            "stity": core_config.load_pipeline(settings.stity.pipeline),
        },
        root="server config",
    )
