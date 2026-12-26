import unittest

from app.services.metrics import WaterfallMetrics


class WaterfallMetricsTests(unittest.TestCase):
    def test_prometheus_export_format(self):
        m = WaterfallMetrics()
        m.observe_ms("vad", 1.2)
        m.observe_ms("asr", 58.4)
        m.observe_ms("mt", 210.0)
        m.observe_ms("tts", 180.0)
        m.inc("stity_barge_in_total", 2)
        text = m.render_prometheus(room_stats={"active_rooms": 1, "active_participants": 3, "degraded_translators": 0})
        self.assertIn('stity_stage_latency_ms_bucket{stage="asr",le="100"} 1', text)
        self.assertIn('stity_stage_latency_ms_count{stage="tts"} 1', text)
        self.assertIn("stity_barge_in_total 2", text)
        self.assertIn("stity_active_rooms 1", text)
        self.assertIn("stity_active_participants 3", text)


if __name__ == "__main__":
    unittest.main()
