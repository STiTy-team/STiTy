import os
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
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


class Section(BaseModel):
    """A misspelt name stops the start instead of leaving a feature off without a word."""

    model_config = ConfigDict(extra="forbid")


class CorsSettings(Section):
    allow_origins: list[str] = ["http://localhost:8081"]
    allow_origin_regex: str | None = None
    allow_methods: list[str] = ["*"]
    allow_headers: list[str] = ["*"]


class ServerSettings(Section):
    host: str = "127.0.0.1"
    port: int = 8765
    cors: CorsSettings = CorsSettings()


class RecordingSettings(Section):
    allowed: bool = False
    dir: Path = get_project_root() / "server" / "logs" / "recordings"


class CopilotSettings(Section):
    enabled: bool = False


class TtsSettings(Section):
    enabled: bool = False
    max_queue: int = Field(default=8, ge=1)
    max_wait_ms: int = Field(default=1500, ge=0)
    timeout_sec: float = Field(default=8.0, gt=0)
    start_timeout_sec: float = Field(default=60.0, gt=0)
    python_bin: Path | None = None


class ResumeSettings(Section):
    hold_sec: float = Field(default=45.0, ge=0)


class RoomSettings(Section):
    max_open: int | None = Field(default=None, ge=1)


class StitySettings(Section):
    pipeline: str


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STITY_", env_nested_delimiter="__")

    server: ServerSettings = ServerSettings()
    recording: RecordingSettings = RecordingSettings()
    copilot: CopilotSettings = CopilotSettings()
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
        files = [f for f in (BASE_FILE, LOCAL_OVERLAY) if f.is_file()]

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
    tts: TtsSettings = TtsSettings()
    resume: ResumeSettings = ResumeSettings()
    rooms: RoomSettings = RoomSettings()
    pipeline_name: str
    stity: PipelineConfig


def _unknown_sections(names: Iterable[str]) -> list[str]:
    known = {f"STITY_{section}".upper() for section in AppSettings.model_fields}
    return sorted(name for name in names if name.upper().startswith("STITY_") and "__" in name
                  and name.upper().split("__", 1)[0] not in known)


def load_config() -> ServerConfig:
    if unknown := _unknown_sections(os.environ):
        raise ValueError(f"unknown settings in the environment: {', '.join(unknown)}")
    settings = AppSettings()
    return ServerConfig.parse(
        {
            "server": settings.server.model_dump(),
            "recording": settings.recording.model_dump(),
            "copilot": settings.copilot.model_dump(),
            "tts": settings.tts.model_dump(),
            "resume": settings.resume.model_dump(),
            "rooms": settings.rooms.model_dump(),
            "pipeline_name": settings.stity.pipeline,
            "stity": core_config.load_pipeline(settings.stity.pipeline),
        },
        root="server config",
    )
