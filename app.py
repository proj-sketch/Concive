"""
Concive server (zero external dependencies).

Serves the web dashboard at http://localhost:8000 and proxies streaming chat
requests to your local Ollama instance at http://localhost:11434.

Usage:
    python app.py
"""

import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "127.0.0.1"
PORT = 8000
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "lfm2.5-thinking:latest"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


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

    def do_POST(self):
        if self.path != "/api/chat":
            self.send_json(404, {"error": "Not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self.send_json(400, {"error": f"Invalid JSON body: {exc}"})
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
