import unittest

from app.services.copilot import CopilotTurn, MeetingCopilotSidecar


class MeetingCopilotSidecarTests(unittest.TestCase):
    def test_extracts_bilingual_actions_facts_and_exports(self):
        sidecar = MeetingCopilotSidecar(topic="Launch Sync")
        sidecar.set_speaker_name("Speaker 1", "Emma")
        sidecar.record_turn(
            CopilotTurn(
                segment_id=1,
                speaker="Speaker 1",
                language="ko",
                target_lang="en",
                original="제가 그거 정리해서 11월 3일까지 보내드릴게요.",
                translation="I'll organize that and send it to you by November 3.",
                timestamp_sec=4.2,
            )
        )
        sidecar.record_turn(
            CopilotTurn(
                segment_id=2,
                speaker="Speaker 2",
                language="en",
                target_lang="ko",
                original="Sounds great, thank you!",
                translation="좋아요, 감사합니다!",
                timestamp_sec=7.0,
            )
        )
        sidecar.record_turn(
            CopilotTurn(
                segment_id=3,
                speaker="Speaker 2",
                language="en",
                target_lang="ko",
                original="I'll book it maybe",
                translation="",
                timestamp_sec=9.0,
                unclear=True,
            )
        )
        exported = sidecar.export_json()
        summary = exported["summary"]
        self.assertEqual(summary["turn_count"], 3)
        self.assertEqual(len(summary["action_items"]), 1)
        self.assertEqual(summary["action_items"][0]["speaker"], "Emma")
        self.assertTrue(any("11월 3일" in f for f in summary["key_facts"]))
        md = sidecar.export_markdown()
        self.assertIn("# Meeting Notes — Launch Sync", md)
        self.assertIn("**Emma**", md)
        self.assertIn("_(unclear)_", md)


if __name__ == "__main__":
    unittest.main()
