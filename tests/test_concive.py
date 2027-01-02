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
        self.assertNotIn("think", dw_req)

        # Explicit think=False forwards to qwen3.5 but skips lfm2.5-thinking (which leaks raw <think> tags)
        qwen_fast, err = app.validate_chat_payload(
            {"model": "qwen3.5:2b", "messages": [{"role": "user", "content": "Hi"}], "think": False}
        )
        self.assertIsNone(err)
        self.assertIs(app.build_ollama_chat_request(qwen_fast)["think"], False)
        lfm_fast, _ = app.validate_chat_payload(
            {"model": "lfm2.5-thinking:latest", "messages": [{"role": "user", "content": "Hi"}], "think": False}
        )
        self.assertNotIn("think", app.build_ollama_chat_request(lfm_fast))
        self.assertIsNotNone(app.validate_chat_payload({"messages": [{"role": "user", "content": "Hi"}], "think": "yes"})[1])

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

    def test_chat_failure_emits_ndjson_error_when_ollama_unreachable(self):
        real_urlopen = urllib.request.urlopen

        def fake_urlopen(req, *args, **kwargs):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "11434" in url:
                raise urllib.error.URLError("down")
            return real_urlopen(req, *args, **kwargs)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            req = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/chat",
                data=json.dumps({"model": "test", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                records = [json.loads(line) for line in resp.read().decode("utf-8").splitlines() if line.strip()]
            self.assertTrue(any("Could not reach Ollama" in str(r.get("error", "")) and r.get("done") is True for r in records))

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

    def test_effort_search_config_and_helpers(self):
        self.assertEqual(app.EFFORT_SEARCH_CONFIG["Low"]["max_results"], 0)
        self.assertLess(
            app.EFFORT_SEARCH_CONFIG["Medium"]["max_results"],
            app.EFFORT_SEARCH_CONFIG["Max"]["max_results"],
        )
        self.assertFalse(app.should_auto_search("hey", "High"))
        self.assertFalse(app.should_auto_search("What is Python 3.12?", "Low"))
        self.assertTrue(app.should_auto_search("What is Python 3.12?", "Medium"))
        self.assertTrue(app.should_auto_search("Explain quantum computing", "Max"))

        # Pure local-clock questions must bypass web search and get local clock context
        for q in (
            "can you tell me what's the today's date",
            "what's today's date?",
            "What is the date today",
            "what day is it today?",
            "what time is it right now?",
            "current date and time",
            "what year is it?",
            "todays date",
        ):
            self.assertTrue(app.is_clock_only_query(q), f"Expected clock-only: {q}")
            self.assertFalse(app.should_auto_search(q, "Max"), f"Should skip search: {q}")

        for q in (
            "what is today's cricket match",
            "today's weather",
            "what is the release date of GTA 6",
            "what time is it in Tokyo?",
            "GST annual return deadline today",
            "what is the date today and latest news",
            "can you tell me who is the captain of current cricket team of indian t20 cricket team",
        ):
            self.assertFalse(app.is_clock_only_query(q), f"Should NOT be clock-only: {q}")

        from datetime import datetime, timezone, timedelta
        fixed_now = datetime(2027, 1, 2, 14, 15, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        clock_ctx = app.format_local_clock_context(fixed_now)
        self.assertIn("Saturday, January 02, 2027 at 02:15 PM", clock_ctx)
        self.assertIn("UTC+05:30", clock_ctx)

        # Query extraction strips filler, deduplicates repeated words, and splits multi-part prompts
        cricket_prompt = (
            "can you tell me who is the captain of current cricket team of indian t20 cricket team "
            "and when will will be the next match and with whom"
        )
        queries = app.build_search_queries(cricket_prompt, max_queries=2)
        self.assertEqual(len(queries), 2)
        self.assertIn("captain", queries[0])
        self.assertIn("indian", queries[0])
        self.assertIn("t20", queries[0])
        self.assertIn("next", queries[1])
        self.assertIn("match", queries[1])
        self.assertIn("indian", queries[1])
        self.assertNotIn("will will", " ".join(queries))

        # Follow-up clause with its own year drops bare inherited year from anchors
        holika_queries = app.build_search_queries("when was holi ka dehan in 2026 and will be in 2027", max_queries=2)
        self.assertEqual(holika_queries, ["holi ka dehan 2026", "holi ka dehan 2027"])

        self.assertTrue(app.is_time_sensitive_query(cricket_prompt))
        self.assertFalse(app.is_time_sensitive_query("Explain binary search trees"))
        self.assertTrue(app._is_tech_query("Compare Python asyncio and Rust tokio"))
        self.assertFalse(app._is_tech_query(cricket_prompt))

        # RSS XML parsing extracts publisher, cleans suffix/HTML, and formats pubDate
        rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item>
            <title>Shreyas confirmed as India T20I captain - Cricinfo</title>
            <link>https://news.google.com/rss/articles/example123</link>
            <pubDate>Sat, 06 Jun 2026 10:00:00 GMT</pubDate>
            <description><![CDATA[<a href="https://example.com">Shreyas confirmed</a> as captain.]]></description>
            <source url="https://www.espncricinfo.com">Cricinfo</source>
          </item>
        </channel></rss>"""
        parsed = app._parse_rss_items(rss_xml, "google_news", limit=3)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["title"], "Shreyas confirmed as India T20I captain")
        self.assertEqual(parsed[0]["domain"], "Cricinfo")
        self.assertEqual(parsed[0]["published"], "Jun 06, 2026")
        self.assertEqual(parsed[0]["snippet"], "Shreyas confirmed as captain.")
        self.assertGreater(parsed[0]["_pub_ts"], 0)

        # Bing News RSS redirect links are unwrapped to the real destination URL
        bing_link = (
            "http://www.bing.com/news/apiclick.aspx?ref=FexRss&url="
            "https%3A%2F%2Fkhelnow.com%2Fcricket%2Fnext-match"
        )
        self.assertEqual(
            app._unwrap_rss_link(bing_link),
            "https://khelnow.com/cricket/next-match",
        )

        # Wikipedia curid URL uses extracts JSON API instead of scraping HTML chrome
        wiki_resp = mock.MagicMock()
        wiki_resp.read.return_value = json.dumps(
            {"query": {"pages": {"12345": {"extract": "Clean Wikipedia intro paragraph."}}}}
        ).encode("utf-8")
        wiki_resp.__enter__.return_value = wiki_resp
        with mock.patch("urllib.request.urlopen", return_value=wiki_resp):
            self.assertEqual(
                app._fetch_page_excerpt("https://en.wikipedia.org/?curid=12345"),
                "Clean Wikipedia intro paragraph.",
            )
        self.assertEqual(app._fetch_page_excerpt("https://news.google.com/rss/articles/example123"), "")

        sources = [
            {
                "title": "Python 3.12",
                "url": "https://python.org",
                "domain": "python.org",
                "published": "Dec 28, 2026",
                "snippet": "Release notes.",
            },
        ]
        ctx = app.format_sources_context(sources)
        self.assertIn("Today's date is", ctx)
        self.assertNotIn("October 2023", ctx)
        self.assertIn("Article posted: Dec 28, 2026", ctx)
        self.assertIn("Never confuse", ctx)
        self.assertIn("[1] Python 3.12", ctx)
        self.assertIn("Release notes.", ctx)

        # Headline-only items score below informative snippets
        headline_only = {
            "title": "Diwali 2027 Date and Time: When is Deepawali?",
            "snippet": "Diwali 2027 Date and Time: When is Deepawali?",
            "source": "google_news",
            "_pub_ts": 0.0,
        }
        rich_snippet = {
            "title": "Diwali 2027: Dhanteras, Diwali & Bhai Dooj",
            "snippet": "Diwali 2027 is on Friday, 29 October 2027 according to Hindu panchang.",
            "source": "bing_web",
            "_pub_ts": 0.0,
        }
        self.assertGreater(
            app._score_search_item(rich_snippet, ["diwali", "2027"], True, 0.0),
            app._score_search_item(headline_only, ["diwali", "2027"], True, 0.0),
        )

        # Text extractor skips boilerplate and selects matching date list/paragraph items
        sample_html = (
            "<p>Listen to this article in summarized format on our WhatsApp channel.</p>"
            "<ul><li>October 29: Diwali and Kartik Amavasya festival celebration</li>"
            "<li>October 30: Govardhan Puja celebration across India</li></ul>"
        )
        ext = app._TextExtractor()
        ext.feed(sample_html)
        extracted = ext.get_text(limit=400, query_terms=["diwali", "2027"])
        self.assertIn("October 29: Diwali", extracted)
        self.assertNotIn("WhatsApp", extracted)

        orig_msgs = [{"role": "user", "content": "What changed in Python?"}]
        injected = app.inject_context_into_last_user(orig_msgs, ctx)
        self.assertEqual(orig_msgs[0]["content"], "What changed in Python?")
        self.assertEqual(len(injected), 1)
        self.assertEqual(injected[0]["role"], "user")
        self.assertIn("[1] Python 3.12", injected[0]["content"])
        self.assertIn("User question: What changed in Python?", injected[0]["content"])
        self.assertEqual(app.run_effort_search("hi", "Low"), [])

        # Non-inverted temperature curve across all Effort tiers
        for tier, profile in app.EFFORT_PROFILES.items():
            self.assertLessEqual(profile["temperature"], 0.45, f"Temperature too high on {tier}")

        # web_mode & use_groq_router validation
        self.assertIsNotNone(app.validate_chat_payload({"messages": [{"role": "user", "content": "hi"}], "web_mode": "invalid"})[1])
        self.assertIsNotNone(app.validate_chat_payload({"messages": [{"role": "user", "content": "hi"}], "use_groq_router": "yes"})[1])
        v_ok, err = app.validate_chat_payload(
            {"messages": [{"role": "user", "content": "hi"}], "web_mode": "off", "use_groq_router": True}
        )
        self.assertIsNone(err)
        self.assertEqual(v_ok["web_mode"], "off")
        self.assertTrue(v_ok["use_groq_router"])

        # Capability-aware Ollama /api/show thinking metadata & request translation
        eff_meta = app._derive_ollama_model_meta(
            "gpt-oss:20b", ["thinking"], {"values": ["low", "medium", "high"], "default": "medium"}
        )
        self.assertEqual(eff_meta["thinking_mode"], "effort")
        v_high, _ = app.validate_chat_payload(
            {"model": "gpt-oss:20b", "messages": [{"role": "user", "content": "Analyze"}], "effort": "High", "think": True}
        )
        req_eff = app.build_ollama_chat_request(v_high, model_meta=eff_meta)
        self.assertEqual(req_eff["think"], "high")
        self.assertEqual(req_eff["messages"][0]["role"], "system")
        self.assertIn("thorough", req_eff["messages"][0]["content"].lower())

        lfm_meta = app._derive_ollama_model_meta("lfm2.5-thinking:latest", ["thinking"], {"values": [True, False]})
        self.assertEqual(lfm_meta["thinking_mode"], "always")
        v_lfm, _ = app.validate_chat_payload(
            {"model": "lfm2.5-thinking:latest", "messages": [{"role": "user", "content": "Hi"}], "think": False}
        )
        self.assertNotIn("think", app.build_ollama_chat_request(v_lfm, model_meta=lfm_meta))

        # Smart search intent gating (skips coding/textbook in auto; keeps volatile; honors off/on; handles router failure)
        self.assertFalse(
            app.classify_search_intent(
                "Write a python binary search function and explain its time complexity",
                "auto",
                "groq:openai/gpt-oss-120b",
                "High",
            )["needs_search"]
        )
        self.assertFalse(
            app.classify_search_intent("Explain how transformer attention works", "auto", "qwen2.5-coder:1.5b", "High")["needs_search"]
        )
        self.assertFalse(
            app.classify_search_intent("who is the current captain of india t20 team", "off", "groq:openai/gpt-oss-120b", "Max")["needs_search"]
        )
        volatile_intent = app.classify_search_intent(
            "who is the current captain of india t20 team", "auto", "qwen2.5-coder:1.5b", "High", use_groq_router=False
        )
        self.assertTrue(volatile_intent["needs_search"])
        self.assertTrue(volatile_intent["strict_grounding"])
        self.assertEqual(volatile_intent["router"], "heuristic")

        # Offline heuristic router also catches common live questions without Groq router
        for live_q in [
            "who is the coach of indian cricket team",
            "when is the next cricket match of india",
            "when is the next iPhone coming out",
            "who is the governor of RBI",
            "who won the Oscar for best picture",
            "when does IPL start",
            "which team is at the top of the table",
            "who is the richest person in the world",
            "tell me about the new GPT model",
        ]:
            loc_intent = app.classify_search_intent(live_q, "auto", "qwen3.5:2b", "Medium", use_groq_router=False)
            self.assertTrue(loc_intent["needs_search"], f"Expected offline auto-search for: {live_q}")

        # Demote social/video domains behind real reporting on factual queries
        article_item = {
            "title": "India next T20I match schedule",
            "url": "https://khelnow.com/cricket/india-next-t20i",
            "domain": "khelnow.com",
            "snippet": "India will play their next T20I after the Sri Lanka series once BCCI announces it.",
            "published": "Dec 28, 2026",
            "source": "tavily",
            "_pub_ts": 0.0,
        }
        social_item = {
            "title": "India next T20I match schedule",
            "url": "https://www.instagram.com/p/abc123/",
            "domain": "instagram.com",
            "snippet": "India will play their next T20I after the Sri Lanka series once BCCI announces it.",
            "published": "Dec 28, 2026",
            "source": "tavily",
            "_pub_ts": 0.0,
        }
        self.assertGreater(
            app._score_search_item(article_item, ["india", "next", "t20i", "match"], True, 0.0),
            app._score_search_item(social_item, ["india", "next", "t20i", "match"], True, 0.0),
        )

        # Deduplicate repeated leading title prefix in Tavily snippets
        deduped = app._clean_tavily_snippet(
            "India Captain News - Who is the current captain? Shreyas Iyer leads T20Is.",
            limit=200,
            title="India Captain News",
        )
        self.assertEqual(deduped, "Who is the current captain? Shreyas Iyer leads T20Is.")

        # Compact local context shrinks prompt overhead while keeping citation tags
        compact_ctx = app.format_sources_context(
            [dict(article_item, snippet="x" * 700)],
            strict_grounding=True,
            effort="Medium",
            max_snippet_chars=520,
            compact=True,
        )
        self.assertIn("[1]", compact_ctx)
        self.assertLess(len(compact_ctx), len(app.format_sources_context([dict(article_item, snippet="x" * 700)])))

        # Web: On forces search even on Low effort
        forced_on = app.classify_search_intent("Explain binary search", "on", "qwen2.5-coder:1.5b", "Low")
        self.assertTrue(forced_on["needs_search"])

        # Fallback gracefully if Groq router errors/times out
        with mock.patch.object(app, "get_groq_api_key", return_value="gsk_DUMMY"), mock.patch.object(
            app, "_call_groq_router", return_value=None
        ):
            fb = app.classify_search_intent(
                "Tell me what is HRM and how it differs from LLMs", "auto", "groq:openai/gpt-oss-120b", "Extra"
            )
            self.assertTrue(fb["needs_search"])
            self.assertFalse(fb["strict_grounding"])

        # Augmented mode context does NOT handcuff model to headlines or force "concise"
        aug_ctx = app.format_sources_context(sources, strict_grounding=False, effort="Extra")
        self.assertIn("supplement and verify", aug_ctx)
        self.assertIn("do NOT restrict your answer to snippets alone", aug_ctx)
        self.assertNotIn("concise", aug_ctx.lower())

        # Weak headline-only auto-search hits on non-volatile prompts are dropped cleanly
        headline_items = [
            {
                "title": "Some Random Headline About HRM",
                "url": "https://news.google.com/rss/articles/abc",
                "domain": "Example",
                "snippet": "Some Random Headline About HRM",
                "published": "",
                "source": "google_news",
                "_pub_ts": 0.0,
            }
        ]
        with mock.patch.object(app, "get_tavily_api_key", return_value=""), mock.patch.object(
            app, "get_brave_api_key", return_value=""
        ), mock.patch.object(app, "_search_bing_web_rss", return_value=[]), mock.patch.object(
            app, "_search_bing_news_rss", return_value=[]
        ), mock.patch.object(app, "_search_google_news_rss", return_value=headline_items), mock.patch.object(
            app, "_search_ddg_instant", return_value=[]
        ), mock.patch.object(app, "_search_wikipedia", return_value=[]), mock.patch.object(
            app, "_search_hacker_news", return_value=[]
        ):
            dropped = app.run_effort_search(
                "Tell me about HRM", "Medium", queries_override=["HRM"], strict_grounding=False, allow_drop_weak=True
            )
            self.assertEqual(dropped, [])

    def test_groq_cloud_helpers_and_dotenv(self):
        self.assertEqual(
            app.GROQ_CLOUD_MODELS,
            ["groq:openai/gpt-oss-120b", "groq:qwen/qwen3.8-27b"],
        )
        self.assertTrue(app.is_groq_model("groq:openai/gpt-oss-120b"))
        self.assertFalse(app.is_groq_model("gpt-oss:120b-cloud"))
        self.assertEqual(app.strip_groq_prefix("groq:qwen/qwen3.8-27b"), "qwen/qwen3.8-27b")
        self.assertEqual(app.mask_api_key("gsk_DUMMYKEY00001234"), "gsk_DU…1234")

        validated, err = app.validate_chat_payload(
            {
                "model": "groq:openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": "Hello"}],
                "mode": "deep-work",
                "effort": "High",
            }
        )
        self.assertIsNone(err)
        groq_req = app.build_groq_request(validated)
        self.assertEqual(groq_req["model"], "openai/gpt-oss-120b")
        self.assertEqual(groq_req["messages"][0]["role"], "system")
        self.assertEqual(groq_req["reasoning_effort"], "high")
        self.assertEqual(groq_req["reasoning_format"], "parsed")
        self.assertGreater(groq_req["max_tokens"], app.EFFORT_PROFILES["High"]["ollama_num_predict"])
        self.assertTrue(groq_req["stream"])

        # qwen/qwen3.8-27b uses "none" when think=False and "default" when think=True
        qwen_off, _ = app.validate_chat_payload(
            {"model": "groq:qwen/qwen3.8-27b", "messages": [{"role": "user", "content": "Hi"}], "effort": "High", "think": False}
        )
        self.assertEqual(app.build_groq_request(qwen_off)["reasoning_effort"], "none")
        qwen_on, _ = app.validate_chat_payload(
            {"model": "groq:qwen/qwen3.8-27b", "messages": [{"role": "user", "content": "Hi"}], "effort": "Low", "think": True}
        )
        self.assertEqual(app.build_groq_request(qwen_on)["reasoning_effort"], "default")

        txt, reasoning, tok = app.parse_groq_sse_event(
            {
                "choices": [{"delta": {"reasoning": "think", "content": "Hi!"}}],
                "x_groq": {"usage": {"completion_tokens": 12}},
            }
        )
        self.assertEqual((txt, reasoning, tok), ("Hi!", "think", 12))

        with mock.patch.object(app, "save_groq_api_key") as save_mock:
            st_bad, _ = self.post_raw("/api/cloud/config", json.dumps({"provider": "gemini", "api_key": "x"}).encode())
            self.assertEqual(st_bad, 400)
            save_mock.assert_not_called()

            st_ok, data = self.post_raw(
                "/api/cloud/config",
                json.dumps({"provider": "groq", "api_key": "gsk_DUMMYKEY1234"}).encode(),
            )
            self.assertEqual(st_ok, 200)
            save_mock.assert_called_once_with("gsk_DUMMYKEY1234")
            self.assertIn("cloud", data)

        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = os.path.join(tmpdir, ".env")
            with open(env_file, "w", encoding="utf-8") as f:
                f.write("# comment\nOTHER_VAR=hello\n")
            app._write_dotenv_value("GROQ_API_KEY", "gsk_DUMMY", path=env_file)
            self.assertEqual(app._read_dotenv_value("GROQ_API_KEY", path=env_file), "gsk_DUMMY")
            self.assertEqual(app._read_dotenv_value("OTHER_VAR", path=env_file), "hello")
            app._write_dotenv_value("GROQ_API_KEY", "", path=env_file)
            self.assertEqual(app._read_dotenv_value("GROQ_API_KEY", path=env_file), "")
            self.assertEqual(app._read_dotenv_value("OTHER_VAR", path=env_file), "hello")

    def test_blood_browser_ssrf_guard_and_safe_wrapper(self):
        # Reject non-https, localhost, RFC1918, link-local, loopback
        for bad_url in (
            "http://example.com",
            "file:///etc/passwd",
            "https://localhost/secret",
            "https://127.0.0.1:11434/api/tags",
            "https://192.168.1.1/admin",
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.5/",
            "https://printer.local/",
        ):
            self.assertFalse(app._is_safe_public_https_url(bad_url), f"Expected blocked: {bad_url}")

        with mock.patch("socket.getaddrinfo", return_value=[(None, None, None, None, ("93.184.216.34", 443))]):
            self.assertTrue(app._is_safe_public_https_url("https://example.com/docs"))
            self.assertEqual(
                app._extract_explicit_urls("Summarize https://example.com/docs. Thanks!"),
                ["https://example.com/docs"],
            )

        # Reject private DNS resolution (DNS rebinding / internal hostnames)
        with mock.patch("socket.getaddrinfo", return_value=[(None, None, None, None, ("127.0.0.1", 443))]):
            self.assertFalse(app._is_safe_public_https_url("https://rebind.example"))

        # Sanitized subprocess env drops API keys and disables update notifier
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_SECRET", "TAVILY_API_KEY": "tvly_SECRET", "PATH": "/usr/bin"}):
            env = app._sanitized_subprocess_env()
            self.assertNotIn("GROQ_API_KEY", env)
            self.assertNotIn("TAVILY_API_KEY", env)
            self.assertEqual(env.get("BLOOD_BROWSER_NO_UPDATE_NOTIFIER"), "1")

        # Subprocess wrapper uses shell=False, enforces timeout, returns Markdown, and falls back on error
        fake_proc = mock.Mock(returncode=0, stdout="# Example Title\n\nClean rendered markdown content exceeding eighty characters in length for verification.")
        with mock.patch.object(app, "find_blood_browser_binary", return_value="C:\\fake\\blood-browser.exe"), mock.patch.object(
            app, "_is_safe_public_https_url", return_value=True
        ), mock.patch("subprocess.run", return_value=fake_proc) as run_mock:
            md = app._fetch_page_markdown_blood_browser("https://example.com/post", limit=500)
            self.assertIn("# Example Title", md)
            args, kwargs = run_mock.call_args
            self.assertEqual(args[0], ["C:\\fake\\blood-browser.exe", "markdown", "https://example.com/post"])
            self.assertIs(kwargs.get("shell"), False)
            self.assertEqual(kwargs.get("timeout"), 8)
            self.assertNotIn("GROQ_API_KEY", kwargs.get("env") or {})

        # Non-zero exit or timeout returns empty string so _fetch_page_excerpt falls back cleanly
        with mock.patch.object(app, "find_blood_browser_binary", return_value="C:\\fake\\blood-browser.exe"), mock.patch.object(
            app, "_is_safe_public_https_url", return_value=True
        ), mock.patch("subprocess.run", side_effect=app.subprocess.TimeoutExpired("blood-browser", 8)):
            self.assertEqual(app._fetch_page_markdown_blood_browser("https://example.com/slow"), "")

        # Validate use_blood_browser payload field
        self.assertIsNotNone(app.validate_chat_payload({"messages": [{"role": "user", "content": "hi"}], "use_blood_browser": "yes"})[1])
        v, err = app.validate_chat_payload({"messages": [{"role": "user", "content": "hi"}], "use_blood_browser": True})
        self.assertIsNone(err)
        self.assertTrue(v["use_blood_browser"])

        # Tavily time-sensitive search sends topic="news", time_range="month", search_depth="advanced" and parses published_date
        captured_payloads = []
        fake_tav_resp = mock.MagicMock()
        fake_tav_resp.read.return_value = json.dumps(
            {
                "results": [
                    {
                        "title": "India Replaces Suryakumar With Shreyas Iyer",
                        "url": "https://example.org/captain",
                        "content": "# Headline\nShreyas Iyer was named India T20I captain in June 2026.",
                        "published_date": "Thu, 24 Dec 2026 18:30:26 GMT",
                        "score": 0.85,
                    },
                    {
                        "title": "India Next T20I Schedule",
                        "url": "https://example.org/next",
                        "content": "No officially announced T20I after Pune; West Indies series likely July 2027.",
                        "published_date": "Sun, 27 Dec 2026 10:36:59 GMT",
                        "score": 0.80,
                    },
                ]
            }
        ).encode("utf-8")
        fake_tav_resp.__enter__.return_value = fake_tav_resp

        def fake_urlopen(req, *args, **kwargs):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return fake_tav_resp

        with mock.patch.object(app, "get_tavily_api_key", return_value="tvly-DUMMY"), mock.patch(
            "urllib.request.urlopen", side_effect=fake_urlopen
        ):
            res = app._search_tavily("current India T20I captain", limit=4, time_sensitive=True, advanced=True)
            self.assertEqual(len(res), 2)
            self.assertEqual(captured_payloads[0]["topic"], "news")
            self.assertEqual(captured_payloads[0]["time_range"], "month")
            self.assertEqual(captured_payloads[0]["search_depth"], "advanced")
            self.assertEqual(res[0]["published"], "Dec 24, 2026")
            self.assertGreater(res[0]["_pub_ts"], 0)
            self.assertNotIn("# ", res[0]["snippet"])


if __name__ == "__main__":
    unittest.main()
