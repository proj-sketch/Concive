"""
Concive server (zero external dependencies).

Serves the web dashboard at http://localhost:8000 and proxies streaming chat
requests to your local Ollama instance at http://localhost:11434.

Usage:
    python app.py
"""

import json
import os
import re
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "127.0.0.1"
PORT = 8000
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "lfm2.5-thinking:latest"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def clean_generated_title(raw_text: str, max_words: int) -> str:
    text = re.sub(r"<think>[\s\S]*?</think>", "", raw_text or "", flags=re.IGNORECASE)
    text = re.sub(r"<think>[\s\S]*$", "", text, flags=re.IGNORECASE)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    title = lines[0] if lines else ""
    title = re.sub(r"^(title\s*[:\-]\s*)", "", title, flags=re.IGNORECASE)
    title = re.sub(r"[*_`#\"'“”‘’]+", "", title)
    title = re.sub(r"[.?!,:;]+$", "", title).strip()
    words = title.split()
    if len(words) > max_words:
        words = words[:max_words]
    title = " ".join(words).strip()
    if title and title == title.lower():
        title = title[0].upper() + title[1:]
    return title


class ChatbotHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Keep terminal output concise
        print(f"[server] {self.address_string()} - {format % args}")

    def send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            index_path = os.path.join(BASE_DIR, "index.html")
            try:
                with open(index_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except FileNotFoundError:
                self.send_json(404, {"error": "index.html not found"})
            return

        if self.path == "/api/status":
            try:
                req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                models = [m["name"] for m in data.get("models", [])]
                selected = DEFAULT_MODEL if DEFAULT_MODEL in models else (models[0] if models else "")
                self.send_json(
                    200,
                    {
                        "connected": True,
                        "ollama_url": OLLAMA_BASE_URL,
                        "models": models,
                        "default_model": selected,
                    },
                )
            except Exception as exc:
                self.send_json(
                    200,
                    {
                        "connected": False,
                        "ollama_url": OLLAMA_BASE_URL,
                        "models": [],
                        "default_model": DEFAULT_MODEL,
                        "error": str(exc),
                    },
                )
            return

        self.send_json(404, {"error": "Not found"})

    def handle_title(self, payload: dict) -> None:
        model = payload.get("model") or DEFAULT_MODEL
        prompt = (payload.get("prompt") or "").strip()
        if not prompt:
            self.send_json(400, {"error": "prompt is required"})
            return

        is_very_long = len(prompt) >= 180 or len(prompt.split()) >= 35
        max_words = 4 if is_very_long else 3
        word_rule = "3 to 4 words" if is_very_long else "2 to 3 words"

        system_msg = (
            "Generate a concise chat title based on what the user is asking. "
            f"Reply with ONLY {word_rule} (strict maximum {max_words} words). "
            "No quotes, no punctuation, no markdown, no explanation."
        )

        request_body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 1024,
            },
        }

        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as upstream:
                data = json.loads(upstream.read().decode("utf-8"))
            raw_content = (data.get("message") or {}).get("content", "")
            title = clean_generated_title(raw_content, max_words)
            self.send_json(200, {"title": title or "New chat", "max_words": max_words})
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            self.send_json(exc.code, {"error": f"Ollama error: {err_body}"})
        except Exception as exc:
            self.send_json(502, {"error": f"Title generation failed: {exc}"})

    def do_POST(self):
        if self.path not in ("/api/chat", "/api/title"):
            self.send_json(404, {"error": "Not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self.send_json(400, {"error": f"Invalid JSON body: {exc}"})
            return

        if self.path == "/api/title":
            self.handle_title(payload)
            return

        model = payload.get("model") or DEFAULT_MODEL
        messages = payload.get("messages", [])
        if not isinstance(messages, list) or not messages:
            self.send_json(400, {"error": "messages must be a non-empty list"})
            return

        ollama_payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "stream": True,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=ollama_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=300) as upstream:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                for line in upstream:
                    if not line:
                        continue
                    try:
                        self.wfile.write(line)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        break
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            self.send_json(exc.code, {"error": f"Ollama error: {err_body}"})
        except Exception as exc:
            self.send_json(
                502,
                {
                    "error": (
                        "Could not reach Ollama at "
                        f"{OLLAMA_BASE_URL}. Make sure Ollama is running. Details: {exc}"
                    )
                },
            )


def main():
    server = ThreadingHTTPServer((HOST, PORT), ChatbotHandler)
    url = f"http://{HOST}:{PORT}"
    print("=" * 56)
    print("  Concive")
    print(f"  Dashboard URL : {url}")
    print(f"  Ollama API    : {OLLAMA_BASE_URL}")
    print("  Press Ctrl+C to stop.")
    print("=" * 56)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
