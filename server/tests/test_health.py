import json
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from starlette.testclient import TestClient

from core.components.translation import usage

from app.api.v1.endpoints import health
from app.config import load_config
from app.services.conversation import conversation as service_module
from app.services.conversation.conversation import ConversationService
from app.services.health import HealthService


class HealthTests(unittest.TestCase):
    def setUp(self):
        config = load_config()
        self.service = ConversationService(config)
        self.health = HealthService(config)

    def ask(self, path):
        app = FastAPI()

        @app.get("/healthz")
        async def healthz():
            return await health.healthz(service=self.health, conversations=self.service)

        @app.get("/metrics")
        async def metrics():
            return await health.metrics(service=self.health, conversations=self.service)

        return TestClient(app).get(path)

    def with_workers(self, **changes):
        workers = {**self.service.worker_health(), **changes}
        return patch.object(service_module, "worker_health", lambda _: workers)

    def test_the_old_fields_stay_and_the_workers_are_added(self):
        reply = self.ask("/healthz").json()
        self.assertEqual(reply["status"], "ok")
        self.assertEqual(reply["runtime"], json.loads(json.dumps(self.service.stats())))
        self.assertEqual(
            (reply["workers"]["recognizer"], reply["workers"]["translation"]), ("ok", "ok")
        )

    def test_trouble_is_degraded_but_still_answers_200(self):
        for trouble in (
            {"recognizer": "stalled"},
            {"recognizer": "behind"},
            {"translation": "behind"},
            {"translation": "paused"},
            {"usage_unsaved": 1},
            {"paid_calls_blocked": 1},
        ):
            with self.subTest(trouble), self.with_workers(**trouble):
                reply = self.ask("/healthz")
                self.assertEqual((reply.status_code, reply.json()["status"]), (200, "degraded"))

    def test_metrics_have_the_numbers(self):
        with self.with_workers(audio_behind_sec=12.5, recognizers_stalled=1):
            text = self.ask("/metrics").text
        self.assertIn("stity_audio_behind_sec 12.5", text)
        self.assertIn("stity_recognizers_stalled 1", text)
        self.assertIn("stity_active_rooms 0", text)

    def test_unsaved_usage_reaches_the_health(self):
        book = usage.UsageBook("/dev/null/no")
        with patch.dict(usage._books, {"x": book}, clear=True), self.assertLogs(usage.log):
            book.record({"cost": 0.1})
            self.assertEqual(self.service.worker_health()["usage_unsaved"], 1)
            self.assertEqual(self.health.check(self.service), "degraded")


if __name__ == "__main__":
    unittest.main()
