import sys
import threading
import time
import unittest

import numpy as np

from core.components.tts.base import resample_audio, trim_silence
from core.components.tts.clauses import FIRST_WIDTH, NEXT_WIDTH, SLACK, split_clauses, text_width
from core.components.tts.client import SubprocessTtsClient, TtsProcessError
from core.components.tts.voice_profile import EphemeralVoiceBuffer

WORKER = """
import json, sys, time
print("loading noise", flush=True)
for line in sys.stdin:
    req = json.loads(line)
    text = req.get("text", "")
    if text == "die":
        print("ran out of memory", file=sys.stderr, flush=True)
        sys.exit(3)
    if text == "hang":
        time.sleep(60)
    print(json.dumps({"id": req["id"], "ok": True, "text": text}), flush=True)
    if req["cmd"] == "shutdown":
        break
"""


def client(**options):
    return SubprocessTtsClient(command=[sys.executable, "-c", WORKER], **options)


class ClientTests(unittest.TestCase):
    def test_answers_and_ignores_stray_output(self):
        tts = client()
        self.addCleanup(tts.close)
        self.assertEqual(tts.synthesize("hello")["text"], "hello")
        self.assertTrue(tts.alive)

    def test_silent_worker_times_out_and_is_replaced(self):
        tts = client(timeout_sec=0.3)
        self.addCleanup(tts.close)
        tts.start()
        started = time.monotonic()
        with self.assertRaisesRegex(TtsProcessError, "no answer"):
            tts.synthesize("hang")
        self.assertLess(time.monotonic() - started, 3)
        self.assertFalse(tts.alive)
        self.assertEqual(tts.synthesize("again")["text"], "again")

    def test_death_reports_stderr_and_waits_for_an_explicit_start(self):
        tts = client(auto_start=False)
        self.addCleanup(tts.close)
        tts.start()
        with self.assertRaises(TtsProcessError):
            tts.synthesize("die")
        with self.assertRaises(TtsProcessError):
            tts.synthesize("hello")
        tts.start()
        self.assertEqual(tts.synthesize("hello")["text"], "hello")

    def test_concurrent_starts_share_one_process(self):
        tts = client()
        self.addCleanup(tts.close)
        replies = []
        threads = [threading.Thread(target=lambda: replies.append(tts.start())) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(1 for r in replies if r.get("reused")), 5)

    def test_close_interrupts_a_hanging_request(self):
        tts = client(timeout_sec=30)
        tts.start()
        errors = []

        def hang():
            try:
                tts.synthesize("hang")
            except TtsProcessError as e:
                errors.append(e)

        thread = threading.Thread(target=hang)
        thread.start()
        time.sleep(0.1)
        started = time.monotonic()
        tts.close()
        thread.join(5)
        self.assertLess(time.monotonic() - started, 6)
        self.assertEqual(len(errors), 1)
        with self.assertRaises(TtsProcessError):
            tts.synthesize("hello")


class AudioTests(unittest.TestCase):
    def test_resampling_keeps_low_tones_and_removes_what_cannot_fit(self):
        t = np.arange(44100, dtype=np.float32) / 44100
        low = resample_audio(np.sin(2 * np.pi * 440 * t), 44100, 24000)
        high = resample_audio(np.sin(2 * np.pi * 15000 * t), 44100, 24000)
        self.assertEqual(low.size, 24000)
        self.assertAlmostEqual(float(np.sqrt(np.mean(low**2))), 0.707, places=2)
        self.assertLess(float(np.abs(high).max()), 0.01)

    def test_trim_keeps_speech_and_the_asked_tail(self):
        audio = np.concatenate([np.zeros(5000), np.ones(1000), np.zeros(9000)]).astype(np.float32)
        out = trim_silence(audio, 10000, tail_sec=0.1, lead_sec=0.05)
        self.assertEqual(out.size, 500 + 1000 + 1000)

    def test_long_clip_keeps_its_last_seconds(self):
        buffer = EphemeralVoiceBuffer(max_sec=2.0)
        buffer.push("a", np.ones(5 * 16000, dtype=np.float32))
        self.assertEqual(buffer.get_clip("a", min_sec=1.0).size, 32000)


class ClauseTests(unittest.TestCase):
    def texts(self, text):
        return [clause.spoken for clause in split_clauses(text)]

    def test_short_text_stays_whole(self):
        self.assertEqual(self.texts("Okay, thanks. See you."), ["Okay, thanks. See you."])
        self.assertEqual(self.texts(" ?! "), [])

    def test_numbers_and_abbreviations_stay_whole(self):
        text = (
            "The U.S. Navy, e.g. the 7th fleet, paid Dr. Kim $1,250.50 at 3.30 p.m. on Nov. 3, 2026, "
            "for pier No. 5. After that we closed 3 million accounts."
        )
        clauses = self.texts(text)
        self.assertEqual(" ".join(clauses), text)
        self.assertGreater(len(clauses), 1)
        for whole in ("U.S. Navy", "e.g. the", "Dr. Kim $1,250.50", "3.30 p.m.", "Nov. 3, 2026", "No. 5", "3 million"):
            self.assertTrue(any(whole in clause for clause in clauses), whole)

    def test_korean_and_unspaced_text_split_at_punctuation(self):
        self.assertEqual(
            self.texts("회의는 다음 주 목요일로 옮겼습니다. 회의실이 비어 있지 않아서 어쩔 수 없었어요."),
            ["회의는 다음 주 목요일로 옮겼습니다.", "회의실이 비어 있지 않아서 어쩔 수 없었어요."],
        )
        self.assertEqual(
            self.texts("今日はとても天気がいいですね。明日は雨が降るかもしれません。"),
            ["今日はとても天気がいいですね。", "明日は雨が降るかもしれません。"],
        )

    def test_clauses_rejoin_to_the_exact_request(self):
        for text in (
            "  Well, I paid $1,250.50 on Nov. 3, 2026.  It grew by 2.5 percent, or 85,000 people, in one year. \n",
            "2024년 인구는 3,400,000명이었고,  김 박사님은 매년 2.5퍼센트씩 늘어날 것으로 예상합니다. 정말요?",
            "I think we should probably move the meeting to next Thursday because the room is not free",
            "今日はとても天気がいいですね。明日は雨が降るかもしれませんが、傘を持っていけば大丈夫だと思います。",
            "Okay.",
        ):
            clauses = split_clauses(text)
            self.assertEqual("".join(clause.text for clause in clauses), text)
            self.assertTrue(all(clause.spoken for clause in clauses))
            self.assertEqual(len(clauses) > 1, len(text) > 10)

    def test_unpunctuated_text_is_still_bounded(self):
        clauses = self.texts("word " * 80)
        self.assertLessEqual(text_width(clauses[0]), FIRST_WIDTH)
        self.assertLessEqual(max(map(text_width, clauses)), NEXT_WIDTH * SLACK)


if __name__ == "__main__":
    unittest.main()
