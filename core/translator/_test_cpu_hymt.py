import json
import threading
import unittest
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import patch

from core.errors import ProcessError
from core.translator import cpu_hymt
from core.translator.cpu_hymt import CpuHyMTEngine


class CpuHyMTEngineTest(unittest.TestCase):
    def setUp(self):
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                test.asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(test.status)
                self.end_headers()
                with suppress(BrokenPipeError, ConnectionResetError):
                    for piece in test.pieces:
                        self.wfile.write(f"data: {json.dumps(piece)}\n\n".encode())

            def log_message(self, *_):
                pass

        self.status = 200
        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.engine = object.__new__(CpuHyMTEngine)
        self.engine.port = self.server.server_port
        self.engine.process = SimpleNamespace(poll=lambda: None)
        self.engine.tokenizer = lambda text, add_special_tokens: {"input_ids": [ord(c) for c in text]}

    def test_letters_split_over_two_tokens_stay_whole(self):
        self.pieces = [
            {"tokens": [1], "content": "매"},
            {"tokens": [2], "content": "우"},
            {"tokens": [4], "content": " 까"},
            {"tokens": [9], "content": ""},
            {"tokens": [], "content": "", "stop": True},
        ]
        seen = []
        ids = self.engine.generate([1, 9], 96, {9}, on_token=lambda ids: seen.append("".join(map(chr, ids))))
        self.assertEqual("".join(map(chr, ids)), "매우 까")
        self.assertEqual(seen, ["매", "매우", "매우 까"])
        self.assertEqual((self.asked["prompt"], self.asked["n_predict"]), ([1, 9], 96))
        self.assertEqual(self.asked["temperature"], 0.0)

    def test_a_cut_off_reply_is_an_error_and_not_half_a_translation(self):
        self.pieces = [{"content": "half"}]
        with self.assertRaises(ProcessError):
            self.engine.generate([1], 96, {2})

    def test_it_stops_when_nobody_waits_for_the_reply(self):
        self.pieces = [{"content": "one"}, {"content": " two"}, {"content": " three"}, {"content": "", "stop": True}]
        given_up, seen = threading.Event(), []

        def on_token(ids):
            seen.append("".join(map(chr, ids)))
            given_up.set()

        self.assertEqual(self.engine.generate([1], 96, {2}, on_token=on_token, given_up=given_up), [])
        self.assertEqual(seen, ["one"])

    def test_a_refusal_is_an_error(self):
        self.pieces, self.status = [], 500
        with self.assertRaises(ProcessError):
            self.engine.generate([1], 96, {2})

    def test_a_server_that_died_is_started_again(self):
        self.pieces = [{"content": "hi"}, {"content": "", "stop": True}]
        self.engine.process = SimpleNamespace(poll=lambda: -9, returncode=-9)
        starts = []

        def start():
            starts.append(1)
            self.engine.process = SimpleNamespace(poll=lambda: None)

        self.engine._start = start
        for _ in range(2):
            self.assertEqual("".join(map(chr, self.engine.generate([1], 96, {2}))), "hi")
        self.assertEqual(starts, [1])

    def test_without_the_program_it_says_so(self):
        with patch.object(cpu_hymt, "find_program", return_value=None), self.assertRaises(ProcessError):
            CpuHyMTEngine("tencent/Hy-MT2-1.8B")


if __name__ == "__main__":
    unittest.main()
