from core.pipeline import describe

from app.config import ServerConfig


class HealthService:
    def __init__(self, config: ServerConfig):
        self._config = config

    def runtime(self, conversations=None) -> dict | None:
        if conversations is None:
            return None
        return conversations.stats()

    def check(self, conversations=None) -> str:
        stats = self.runtime(conversations)
        if stats and stats.get("degraded_translators", 0) > 0:
            return "degraded"
        return "ok"

    def pipeline(self) -> dict:
        return describe(self._config)
