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
        """`ok`, or `degraded` while the server runs but gives people less than it should."""
        if conversations is None:
            return "ok"
        workers = conversations.worker_health()
        healthy = (
            not conversations.stats().get("degraded_translators")
            and workers["recognizer"] == "ok"
            and workers["translation"] == "ok"
            and not workers["usage_unsaved"]
            and not workers["paid_calls_blocked"]
        )
        return "ok" if healthy else "degraded"

    def pipeline(self) -> dict:
        return describe(self._config)
