import io
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import app  # noqa: E402


class TestValidationAndConfig(unittest.TestCase):
    def test_content_length_validation(self):
        self.assertEqual(app.parse_content_length(None)[1][0], 400)
        self.assertEqual(app.parse_content_length("")[1][0], 400)
        self.assertEqual(app.parse_content_length("abc")[1][0], 400)
        self.assertEqual(app.parse_content_length("-5")[1][0], 400)
        self.assertEqual(app.parse_content_length("0")[1][0], 400)
        self.assertEqual(app.parse_content_length(str(app.MAX_BODY_BYTES + 1))[1][0], 413)
        self.assertEqual(app.parse_content_length("42"), (42, None))

    def test_chat_payload_validation(self):
        self.assertIsNotNone(app.validate_chat_payload(["not", "object"])[1])
        self.assertIsNotNone(app.validate_chat_payload({"model": 123, "messages": []})[1])
        self.assertIsNotNone(app.validate_chat_payload({"model": "a" * 201, "messages": [{"role": "user", "content": "hi"}]})[1])
        self.assertIsNotNone(app.validate_chat_payload({"messages": []})[1])
        self.assertIsNotNone(app.validate_chat_payload({"messages": ["bad"]})[1])
        self.assertIsNotNone(app.validate_chat_payload({"messages": [{"role": "tool", "content": "x"}]})[1])
        self.assertIsNotNone(app.validate_chat_payload({"messages": [{"role": "user", "content": 42}]})[1])
        self.assertIsNotNone(app.validate_chat_payload({"messages": [{"role": "user", "content": "hi"}], "mode": "invalid"})[1])
        self.assertIsNotNone(app.validate_chat_payload({"messages": [{"role": "user", "content": "hi"}], "effort": "Ultra"})[1])
        self.assertIsNotNone(app.validate_chat_payload({"messages": [{"role": "user", "content": "hi"}], "speed_mode": "Warp"})[1])

        valid, err = app.validate_chat_payload(
            {
                "model": "qwen2.5-coder:1.5b",
                "messages": [{"role": "user", "content": "Hello"}],
                "mode": "deep-work",
                "effort": "High",
                "speed_mode": "Careful",
            }
        )
        self.assertIsNone(err)
        self.assertEqual(valid["model"], "qwen2.5-coder:1.5b")
        self.assertEqual(valid["mode"], "deep-work")
        self.assertEqual(valid["effort"], "High")
        self.assertEqual(valid["speed_mode"], "Careful")

    def test_title_payload_validation(self):
        self.assertIsNotNone(app.validate_title_payload(None)[1])
        self.assertIsNotNone(app.validate_title_payload({"prompt": "   "})[1])
        self.assertIsNotNone(app.validate_title_payload({"prompt": 123})[1])
        valid, err = app.validate_title_payload({"model": "lfm2.5-thinking:latest", "prompt": "  Hello world  "})
        self.assertIsNone(err)
        self.assertEqual(valid["prompt"], "Hello world")

    def test_effort_and_deep_work_translation(self):
        chat_low, _ = app.validate_chat_payload({"messages": [{"role": "user", "content": "Hi"}], "effort": "Low"})
        chat_max, _ = app.validate_chat_payload({"messages": [{"role": "user", "content": "Hi"}], "effort": "Max"})
        req_low = app.build_ollama_chat_request(chat_low)
        req_max = app.build_ollama_chat_request(chat_max)
        self.assertLess(req_low["options"]["num_predict"], req_max["options"]["num_predict"])
        self.assertLess(req_low["options"]["num_ctx"], req_max["options"]["num_ctx"])
        self.assertEqual(req_low["messages"][0]["role"], "user")

        dw, _ = app.validate_chat_payload(
            {
                "messages": [{"role": "user", "content": "Build parser"}],
                "mode": "deep-work",
                "effort": "Medium",
                "speed_mode": "Careful",
            }
        )
        dw_req = app.build_ollama_chat_request(dw)
        self.assertEqual(dw_req["messages"][0]["role"], "system")
        self.assertIn("Deep work", dw_req["messages"][0]["content"])
        self.assertLess(dw_req["options"]["temperature"], app.EFFORT_OPTIONS_MAP["Medium"]["temperature"])

    def test_title_request_token_budget_and_cleaning(self):
        short_body, short_max = app.build_title_request("m", "Explain REST APIs")
        self.assertEqual(short_max, 3)
        self.assertEqual(short_body["options"]["num_predict"], app.TITLE_NUM_PREDICT)
        self.assertLessEqual(short_body["options"]["num_predict"], 64)

        long_prompt = " ".join(["architecture"] * 40)
        long_body, long_max = app.build_title_request("m", long_prompt)
        self.assertEqual(long_max, 4)
        self.assertEqual(long_body["options"]["num_predict"], app.TITLE_NUM_PREDICT)

        cleaned = app.clean_generated_title('<think>internal thoughts</think>\nTitle: "Simple Chocolate Cake!"', 3)
        self.assertEqual(cleaned, "Simple Chocolate Cake")


class TestStreamingHelpers(unittest.TestCase):
    def test_iter_ndjson_flushes_trailing_record_without_newline(self):
        chunks = [b'{"message":{"content":"Hel', b'lo"}}\n{"done":true}']
        lines = list(app.iter_ndjson_lines(chunks))
        parsed = [json.loads(line.decode("utf-8")) for line in lines]
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["message"]["content"], "Hello")
        self.assertTrue(parsed[1]["done"])

    def test_stream_upstream_emits_ndjson_error_after_headers(self):
        handler = app.ChatbotHandler.__new__(app.ChatbotHandler)
        sent_responses = []
        handler.send_response = lambda code: sent_responses.append(code)
        handler.send_header = lambda k, v: None
        handler.end_headers = lambda: None
        handler.wfile = io.BytesIO()

        def failing_upstream():
            yield b'{"message":{"content":"Part"}}\n'
            raise RuntimeError("upstream boom")

        handler.stream_upstream_response(failing_upstream())
        # Must send HTTP 200 exactly once; error must be encoded as NDJSON.
        self.assertEqual(sent_responses, [200])
        records = [json.loads(line) for line in handler.wfile.getvalue().decode("utf-8").splitlines() if line.strip()]
        self.assertEqual(records[0]["message"]["content"], "Part")
        self.assertIn("upstream boom", records[1]["error"])
        self.assertTrue(records[1]["done"])

    def test_stream_upstream_handles_client_disconnect(self):
        handler = app.ChatbotHandler.__new__(app.ChatbotHandler)
        handler.send_response = lambda code: None
        handler.send_header = lambda k, v: None
        handler.end_headers = lambda: None

        class BrokenWriter:
            def write(self, data):
                raise BrokenPipeError("client closed")

            def flush(self):
                pass

        handler.wfile = BrokenWriter()
        handler.stream_upstream_response([b'{"message":{"content":"Hi"}}\n'])


class TestHttpApiEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), app.ChatbotHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def post_raw(self, path: str, body: bytes, headers: dict = None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=body,
            headers=headers or {"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_rejects_non_object_and_invalid_messages(self):
        status, data = self.post_raw("/api/chat", b"[1,2,3]")
        self.assertEqual(status, 400)
        self.assertIn("JSON object", data["error"])

        status, data = self.post_raw("/api/chat", json.dumps({"messages": [{"role": "bad", "content": "hi"}]}).encode())
        self.assertEqual(status, 400)
        self.assertIn("role", data["error"])

    def test_rejects_oversized_body(self):
        oversized = b'{"x":"' + b"a" * app.MAX_BODY_BYTES + b'"}'
        status, data = self.post_raw("/api/chat", oversized)
        self.assertEqual(status, 413)
        self.assertIn("maximum size", data["error"])

    def test_chat_failure_returns_502_when_ollama_unreachable(self):
        real_urlopen = urllib.request.urlopen

        def fake_urlopen(req, *args, **kwargs):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "11434" in url:
                raise urllib.error.URLError("down")
            return real_urlopen(req, *args, **kwargs)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            status, data = self.post_raw(
                "/api/chat",
                json.dumps({"model": "test", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            )
            self.assertEqual(status, 502)
            self.assertIn("Could not reach Ollama", data["error"])

    def test_chat_deep_link_route_serves_index(self):
        self.assertTrue(app.is_index_route("/"))
        self.assertTrue(app.is_index_route("/chat/c-abc12345"))
        self.assertTrue(app.is_index_route("/chat/c-abc12345/"))
        self.assertTrue(app.is_index_route("/chat/c-abc12345?ref=copy"))
        self.assertFalse(app.is_index_route("/chat/../app.py"))
        self.assertFalse(app.is_index_route("/chat/"))

        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/chat/c-abc12345", timeout=5) as resp:
            body = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("<title>Concive by Ramanujan</title>", body)

    def test_transcribe_endpoint_validates_and_transcribes(self):
        # Missing/empty body
        status, data = self.post_raw("/api/transcribe", b"", headers={"Content-Type": "audio/webm"})
        self.assertEqual(status, 400)
        self.assertIn("empty", data["error"].lower())

        # Successful mocked transcription
        fake_result = mock.Mock(text="  Hello from TinyASR  ")
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = fake_result
        with mock.patch.object(app, "TINYASR_AVAILABLE", True), mock.patch.object(app, "get_asr_model", return_value=fake_model):
            status, data = self.post_raw(
                "/api/transcribe",
                b"fake-audio-bytes",
                headers={"Content-Type": "audio/webm"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(data["text"], "Hello from TinyASR")
            self.assertEqual(data["engine"], "tinyasr")

        # Graceful 503 when tinyasr is unavailable
        with mock.patch.object(app, "TINYASR_AVAILABLE", False):
            status, data = self.post_raw(
                "/api/transcribe",
                b"fake-audio-bytes",
                headers={"Content-Type": "audio/webm"},
            )
            self.assertEqual(status, 503)
            self.assertIn("TinyASR", data["error"])

    def test_realtime_stream_endpoints_and_formatter(self):
        class Word:
            def __init__(self, text, join=False):
                self.text = text
                self.join = join

        class Commit:
            def __init__(self, words):
                self.words = tuple(words)

        class Partial:
            def __init__(self, open_words, tail_words=()):
                self.open = tuple(open_words)
                self.tail = tuple(tail_words)

        committed, partial = app.format_stream_events(
            [Commit([Word("Hello"), Word(",", join=True), Word("world")]), Partial([Word("how")], [Word("are")])]
        )
        self.assertEqual(committed, "Hello, world")
        self.assertEqual(partial, "how are")

        # Empty events must return partial=None so the frontend preserves its live draft
        self.assertEqual(app.format_stream_events([]), ("", None))
        # Commit without trailing Partial resets draft to empty string
        self.assertEqual(app.format_stream_events([Commit([Word("Done")])]), ("Done", ""))

        fake_stream = mock.Mock()
        fake_stream.push.return_value = [Partial([Word("hel")])]
        fake_stream.finish.return_value = [Commit([Word("hello"), Word("there")])]
        fake_model = mock.Mock()
        fake_model.stream.return_value = fake_stream

        with mock.patch.object(app, "TINYASR_AVAILABLE", True), mock.patch.object(app, "get_asr_model", return_value=fake_model):
            st, start = self.post_raw("/api/transcribe/stream/start", json.dumps({"model": "en-es-it-pt", "lang": "en"}).encode())
            self.assertEqual(st, 200)
            sid = start["session_id"]

            # Odd byte length PCM rejected cleanly
            st_bad, _ = self.post_raw(f"/api/transcribe/stream/push?session={sid}", b"\x00\x01\x02", headers={"Content-Type": "application/octet-stream"})
            self.assertEqual(st_bad, 400)

            st_push, pushed = self.post_raw(f"/api/transcribe/stream/push?session={sid}", b"\x00\x00" * 160, headers={"Content-Type": "application/octet-stream"})
            self.assertEqual(st_push, 200)
            self.assertEqual(pushed["partial"], "hel")

            st_fin, fin = self.post_raw(f"/api/transcribe/stream/finish?session={sid}", b"{}")
            self.assertEqual(st_fin, 200)
            self.assertEqual(fin["committed"], "hello there")


if __name__ == "__main__":
    unittest.main()
