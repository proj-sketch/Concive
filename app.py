"""
Concive by Ramanujan server (zero external dependencies).

Serves the web dashboard at http://localhost:8000 and proxies streaming chat
requests to your local Ollama instance at http://localhost:11434.

Usage:
    python app.py
"""

import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

try:
    import tinyasr  # type: ignore

    TINYASR_AVAILABLE = True
except ImportError:
    tinyasr = None
    TINYASR_AVAILABLE = False

try:
    from faster_whisper import WhisperModel  # type: ignore

    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    WhisperModel = None
    FASTER_WHISPER_AVAILABLE = False

HOST = "127.0.0.1"
PORT = 8000
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "lfm2.5-thinking:latest"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MiB
MAX_MESSAGES = 500
MAX_MODEL_LEN = 200
TITLE_NUM_PREDICT = 64
TINYASR_DEFAULT_MODEL = "hi-mr-ur"
TINYASR_DEFAULT_LANGUAGE = "hi"

ALLOWED_ROLES = {"system", "user", "assistant"}
ALLOWED_MODES = {"chat", "deep-work"}
ALLOWED_SPEED_MODES = {"Turbo", "Balanced", "Careful"}

EFFORT_OPTIONS_MAP = {
    "Low": {"temperature": 0.2, "num_predict": 512, "num_ctx": 2048},
    "Medium": {"temperature": 0.5, "num_predict": 1536, "num_ctx": 4096},
    "High": {"temperature": 0.6, "num_predict": 2560, "num_ctx": 8192},
    "Extra": {"temperature": 0.7, "num_predict": 4096, "num_ctx": 12288},
    "Max": {"temperature": 0.8, "num_predict": 8192, "num_ctx": 16384},
}

DEEP_WORK_SYSTEM_PROMPT = (
    "You are operating in Deep work mode. Approach the request methodically: "
    "state key assumptions, provide structured step-by-step reasoning and concrete "
    "solutions, call out edge cases or trade-offs, and include verification steps."
)

_capabilities_lock = threading.Lock()
_capabilities_cache: dict = {}

_asr_lock = threading.Lock()
_asr_models: dict = {}
_whisper_lock = threading.Lock()
_whisper_models: dict = {}
_asr_streams_lock = threading.Lock()
_asr_streams: dict = {}

MAX_PCM_CHUNK_BYTES = 64000  # 2 seconds at 16 kHz mono s16le
TINYASR_MAX_PUSH_BYTES = 32000  # TinyASR accepts up to 1 second per push
ASR_STREAM_TTL_SECONDS = 120
MAX_ASR_STREAMS = 4


def get_asr_model(model_id: str = TINYASR_DEFAULT_MODEL):
    if not TINYASR_AVAILABLE:
        raise RuntimeError("TinyASR is not installed. Run: pip install --only-binary=:all: tinyasr")
    with _asr_lock:
        if model_id not in _asr_models:
            _asr_models[model_id] = tinyasr.Model(model_id, threads=4)
        return _asr_models[model_id]


def get_whisper_model(model_size: str = "base"):
    if not FASTER_WHISPER_AVAILABLE:
        raise RuntimeError("faster-whisper is not installed. Run: pip install faster-whisper")
    with _whisper_lock:
        if model_size not in _whisper_models:
            _whisper_models[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
        return _whisper_models[model_size]


def join_tinyasr_words(words) -> str:
    parts = []
    for w in words or ():
        txt = getattr(w, "text", "") or ""
        if not txt:
            continue
        if parts and not getattr(w, "join", False):
            parts.append(" ")
        parts.append(txt)
    return "".join(parts)


def format_stream_events(events) -> Tuple[str, Optional[str]]:
    committed_parts = []
    partial_text: Optional[str] = None
    for ev in events or ():
        ev_name = type(ev).__name__
        if ev_name == "Commit":
            text = join_tinyasr_words(getattr(ev, "words", ()))
            if text:
                committed_parts.append(text)
            partial_text = ""
        elif ev_name == "Partial":
            words = tuple(getattr(ev, "open", ())) + tuple(getattr(ev, "tail", ()))
            partial_text = join_tinyasr_words(words).strip()
    committed = " ".join(p.strip() for p in committed_parts if p.strip())
    return committed, partial_text


def cleanup_stale_asr_streams() -> None:
    now = time.monotonic()
    stale = []
    with _asr_streams_lock:
        for sid, entry in list(_asr_streams.items()):
            if now - entry["updated_at"] > ASR_STREAM_TTL_SECONDS:
                stale.append(_asr_streams.pop(sid))
    for entry in stale:
        try:
            entry["stream"].close()
        except Exception:
            pass


def build_asr_status() -> dict:
    return {
        "available": TINYASR_AVAILABLE or FASTER_WHISPER_AVAILABLE,
        "engine": "tinyasr" if TINYASR_AVAILABLE else ("faster_whisper" if FASTER_WHISPER_AVAILABLE else ""),
        "streaming": TINYASR_AVAILABLE,
        "default_model": TINYASR_DEFAULT_MODEL,
        "default_language": TINYASR_DEFAULT_LANGUAGE,
        "engines": {
            "tinyasr": {
                "available": TINYASR_AVAILABLE,
                "streaming": True,
                "label": "TinyASR (Real-Time)",
            },
            "faster_whisper": {
                "available": FASTER_WHISPER_AVAILABLE,
                "streaming": False,
                "label": "faster-whisper (Accurate)",
            },
        },
    }


def audio_suffix_for_content_type(content_type: str) -> str:
    ct = (content_type or "").lower()
    if "webm" in ct:
        return ".webm"
    if "ogg" in ct:
        return ".ogg"
    if "wav" in ct:
        return ".wav"
    if "mp4" in ct or "m4a" in ct:
        return ".m4a"
    if "mpeg" in ct or "mp3" in ct:
        return ".mp3"
    return ".webm"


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


def parse_content_length(header_value: Optional[str], max_bytes: int = MAX_BODY_BYTES) -> Tuple[Optional[int], Optional[Tuple[int, str]]]:
    if header_value is None:
        return None, (400, "Missing Content-Length header")
    raw = str(header_value).strip()
    if not raw.isdigit():
        return None, (400, "Invalid Content-Length header")
    length = int(raw)
    if length <= 0:
        return None, (400, "Request body must not be empty")
    if length > max_bytes:
        return None, (413, f"Request body exceeds maximum size of {max_bytes} bytes")
    return length, None


def validate_model_name(raw_model: Any) -> Tuple[Optional[str], Optional[str]]:
    if raw_model is None or raw_model == "":
        return DEFAULT_MODEL, None
    if not isinstance(raw_model, str):
        return None, "model must be a string"
    model = raw_model.strip()
    if not model:
        return DEFAULT_MODEL, None
    if len(model) > MAX_MODEL_LEN:
        return None, f"model name must be at most {MAX_MODEL_LEN} characters"
    return model, None


def validate_chat_payload(payload: Any) -> Tuple[Optional[dict], Optional[str]]:
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object"

    model, model_err = validate_model_name(payload.get("model"))
    if model_err:
        return None, model_err

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return None, "messages must be a non-empty list"
    if len(messages) > MAX_MESSAGES:
        return None, f"messages cannot exceed {MAX_MESSAGES} items"

    cleaned_messages = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return None, f"messages[{idx}] must be an object"
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(role, str) or role not in ALLOWED_ROLES:
            return None, f"messages[{idx}].role must be one of: assistant, system, user"
        if not isinstance(content, str):
            return None, f"messages[{idx}].content must be a string"
        cleaned_messages.append({"role": role, "content": content})

    mode = payload.get("mode", "chat")
    if not isinstance(mode, str) or mode not in ALLOWED_MODES:
        return None, "mode must be 'chat' or 'deep-work'"

    effort = payload.get("effort", "Medium")
    if not isinstance(effort, str) or effort not in EFFORT_OPTIONS_MAP:
        return None, f"effort must be one of: {', '.join(EFFORT_OPTIONS_MAP.keys())}"

    speed_mode = payload.get("speed_mode")
    if speed_mode is not None:
        if not isinstance(speed_mode, str) or speed_mode not in ALLOWED_SPEED_MODES:
            return None, f"speed_mode must be one of: {', '.join(sorted(ALLOWED_SPEED_MODES))}"

    return {
        "model": model,
        "messages": cleaned_messages,
        "mode": mode,
        "effort": effort,
        "speed_mode": speed_mode,
    }, None


def validate_title_payload(payload: Any) -> Tuple[Optional[dict], Optional[str]]:
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object"
    model, model_err = validate_model_name(payload.get("model"))
    if model_err:
        return None, model_err
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None, "prompt must be a non-empty string"
    return {"model": model, "prompt": prompt.strip()}, None


def build_ollama_chat_request(validated: dict) -> dict:
    options = dict(EFFORT_OPTIONS_MAP[validated["effort"]])
    speed_mode = validated.get("speed_mode")
    if validated["mode"] == "deep-work" and speed_mode:
        if speed_mode == "Turbo":
            options["temperature"] = min(options["temperature"], 0.35)
            options["num_predict"] = min(options["num_predict"], 1536)
        elif speed_mode == "Careful":
            options["temperature"] = max(0.1, round(options["temperature"] - 0.25, 2))
            options["num_predict"] = min(8192, options["num_predict"] + 1024)

    messages = list(validated["messages"])
    if validated["mode"] == "deep-work":
        messages = [{"role": "system", "content": DEEP_WORK_SYSTEM_PROMPT}] + messages

    return {
        "model": validated["model"],
        "messages": messages,
        "stream": True,
        "options": options,
    }


def build_title_request(model: str, prompt: str) -> Tuple[dict, int]:
    is_very_long = len(prompt) >= 180 or len(prompt.split()) >= 35
    max_words = 4 if is_very_long else 3
    word_rule = "3 to 4 words" if is_very_long else "2 to 3 words"
    system_msg = (
        "Generate a concise chat title based on what the user is asking. "
        f"Reply with ONLY {word_rule} (strict maximum {max_words} words). "
        "No quotes, no punctuation, no markdown, no explanation."
    )
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": TITLE_NUM_PREDICT,
        },
    }
    return body, max_words


CHAT_ROUTE_RE = re.compile(r"^/chat/([A-Za-z0-9_-]{1,64})/?$")


def is_index_route(raw_path: str) -> bool:
    path = urlsplit(raw_path).path
    return path in ("/", "/index.html") or bool(CHAT_ROUTE_RE.match(path))


def fetch_model_capabilities(model_name: str) -> list:
    with _capabilities_lock:
        if model_name in _capabilities_cache:
            return _capabilities_cache[model_name]
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/show",
            data=json.dumps({"name": model_name}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        caps = data.get("capabilities")
        caps_list = [c for c in caps if isinstance(c, str)] if isinstance(caps, list) else []
    except Exception:
        caps_list = []
    with _capabilities_lock:
        _capabilities_cache[model_name] = caps_list
    return caps_list


def fetch_all_capabilities(models: list) -> dict:
    if not models:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(models))) as pool:
        results = list(pool.map(fetch_model_capabilities, models))
    return dict(zip(models, results))


def iter_ndjson_lines(upstream) -> Any:
    """Yield complete NDJSON byte lines, including a final line missing trailing newline."""
    remainder = b""
    for chunk in upstream:
        if not chunk:
            continue
        remainder += chunk
        while b"\n" in remainder:
            line, remainder = remainder.split(b"\n", 1)
            if line.strip():
                yield line + b"\n"
    if remainder.strip():
        yield remainder.strip() + b"\n"


class ChatbotHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[server] {self.address_string()} - {format % args}")

    def send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def read_json_object(self) -> Tuple[Optional[dict], Optional[Tuple[int, str]]]:
        length, err = parse_content_length(self.headers.get("Content-Length"))
        if err:
            return None, err
        raw_body = self.rfile.read(length)
        if len(raw_body) != length:
            return None, (400, "Incomplete request body")
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except UnicodeDecodeError:
            return None, (400, "Request body must be valid UTF-8")
        except json.JSONDecodeError as exc:
            return None, (400, f"Invalid JSON body: {exc.msg}")
        if not isinstance(payload, dict):
            return None, (400, "Request body must be a JSON object")
        return payload, None

    def do_GET(self):
        route_path = urlsplit(self.path).path
        if is_index_route(route_path):
            index_path = os.path.join(BASE_DIR, "index.html")
            try:
                with open(index_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except FileNotFoundError:
                self.send_json(404, {"error": "index.html not found"})
            return

        if route_path == "/api/status":
            try:
                req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                models = [
                    m["name"]
                    for m in data.get("models", [])
                    if isinstance(m, dict) and isinstance(m.get("name"), str)
                ]
                selected = DEFAULT_MODEL if DEFAULT_MODEL in models else (models[0] if models else "")
                capabilities = fetch_all_capabilities(models)
                self.send_json(
                    200,
                    {
                        "connected": True,
                        "ollama_url": OLLAMA_BASE_URL,
                        "models": models,
                        "default_model": selected,
                        "model_capabilities": capabilities,
                        "effort_options": EFFORT_OPTIONS_MAP,
                        "asr": build_asr_status(),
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
                        "model_capabilities": {},
                        "effort_options": EFFORT_OPTIONS_MAP,
                        "asr": build_asr_status(),
                        "error": str(exc),
                    },
                )
            return

        self.send_json(404, {"error": "Not found"})

    def handle_title(self, payload: dict) -> None:
        validated, err = validate_title_payload(payload)
        if err:
            self.send_json(400, {"error": err})
            return

        request_body, max_words = build_title_request(validated["model"], validated["prompt"])
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=60) as upstream:
                data = json.loads(upstream.read().decode("utf-8"))
            raw_content = (data.get("message") or {}).get("content", "")
            title = clean_generated_title(raw_content, max_words)
            self.send_json(200, {"title": title or "", "max_words": max_words, "num_predict": TITLE_NUM_PREDICT})
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            self.send_json(exc.code, {"error": f"Ollama error: {err_body}"})
        except Exception as exc:
            self.send_json(502, {"error": f"Title generation failed: {exc}"})

    def stream_upstream_response(self, upstream) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            for line in iter_ndjson_lines(upstream):
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            # Headers are already sent: emit an NDJSON error record instead of a second HTTP response.
            err_line = (json.dumps({"error": f"Upstream stream error: {exc}", "done": True}) + "\n").encode("utf-8")
            try:
                self.wfile.write(err_line)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def handle_transcribe_stream_start(self) -> None:
        if not TINYASR_AVAILABLE:
            self.send_json(503, {"error": "TinyASR is not installed. Run: pip install --only-binary=:all: tinyasr"})
            return
        cleanup_stale_asr_streams()
        payload = {}
        if self.headers.get("Content-Length"):
            parsed, err = self.read_json_object()
            if err:
                self.send_json(err[0], {"error": err[1]})
                return
            payload = parsed
        model_id = str(payload.get("model") or TINYASR_DEFAULT_MODEL).strip() or TINYASR_DEFAULT_MODEL
        language_raw = payload.get("lang", TINYASR_DEFAULT_LANGUAGE)
        if language_raw is None or (isinstance(language_raw, str) and not language_raw.strip()):
            language = None
        else:
            language = str(language_raw).strip()
        try:
            asr_model = get_asr_model(model_id)
            stream = asr_model.stream(language=language)
        except Exception as exc:
            self.send_json(500, {"error": f"Failed to start TinyASR stream: {exc}"})
            return

        evicted = None
        session_id = uuid.uuid4().hex[:12]
        with _asr_streams_lock:
            if len(_asr_streams) >= MAX_ASR_STREAMS:
                oldest_id = min(_asr_streams, key=lambda k: _asr_streams[k]["updated_at"])
                evicted = _asr_streams.pop(oldest_id)
            _asr_streams[session_id] = {
                "stream": stream,
                "lock": threading.Lock(),
                "updated_at": time.monotonic(),
                "model": model_id,
            }
        if evicted:
            try:
                evicted["stream"].close()
            except Exception:
                pass
        self.send_json(200, {"session_id": session_id, "engine": "tinyasr", "model": model_id})

    def handle_transcribe_stream_push(self, query_string: str) -> None:
        params = parse_qs(query_string or "")
        session_id = (params.get("session", [""])[0] or "").strip()
        if not session_id:
            self.send_json(400, {"error": "Missing session parameter"})
            return
        length, err = parse_content_length(self.headers.get("Content-Length"), max_bytes=MAX_PCM_CHUNK_BYTES)
        if err:
            self.send_json(err[0], {"error": err[1]})
            return
        if length % 2 != 0:
            self.send_json(400, {"error": "PCM audio length must be an even number of bytes (16-bit s16le)"})
            return
        pcm = self.rfile.read(length)
        if len(pcm) != length:
            self.send_json(400, {"error": "Incomplete PCM audio body"})
            return
        with _asr_streams_lock:
            entry = _asr_streams.get(session_id)
        if not entry:
            self.send_json(404, {"error": "ASR stream session not found"})
            return
        try:
            all_events = []
            with entry["lock"]:
                entry["updated_at"] = time.monotonic()
                for offset in range(0, len(pcm), TINYASR_MAX_PUSH_BYTES):
                    chunk = pcm[offset:offset + TINYASR_MAX_PUSH_BYTES]
                    all_events.extend(entry["stream"].push(chunk))
            committed, partial = format_stream_events(all_events)
            self.send_json(200, {"committed": committed, "partial": partial})
        except Exception as exc:
            self.send_json(500, {"error": f"Stream push failed: {exc}"})

    def handle_transcribe_stream_finish(self, query_string: str, cancel: bool = False) -> None:
        params = parse_qs(query_string or "")
        session_id = (params.get("session", [""])[0] or "").strip()
        with _asr_streams_lock:
            entry = _asr_streams.pop(session_id, None) if session_id else None
        if not entry:
            self.send_json(200, {"committed": "", "partial": ""})
            return
        try:
            with entry["lock"]:
                if cancel:
                    entry["stream"].close()
                    self.send_json(200, {"committed": "", "partial": ""})
                else:
                    events = entry["stream"].finish()
                    committed, partial = format_stream_events(events)
                    self.send_json(200, {"committed": committed, "partial": partial})
        except Exception as exc:
            self.send_json(500, {"error": f"Stream finish failed: {exc}"})

    def handle_transcribe(self, query_string: str) -> None:
        params = parse_qs(query_string or "")
        engine = (params.get("engine", ["tinyasr"])[0] or "tinyasr").strip().lower()
        if engine == "faster_whisper":
            if not FASTER_WHISPER_AVAILABLE:
                self.send_json(503, {"error": "faster-whisper is not installed. Run: pip install faster-whisper"})
                return
        elif not TINYASR_AVAILABLE:
            self.send_json(
                503,
                {"error": "TinyASR is not installed. Run: pip install --only-binary=:all: tinyasr"},
            )
            return

        length, err = parse_content_length(self.headers.get("Content-Length"), max_bytes=MAX_AUDIO_BYTES)
        if err:
            status_code, msg = err
            self.send_json(status_code, {"error": msg})
            return

        audio_bytes = self.rfile.read(length)
        if len(audio_bytes) != length:
            self.send_json(400, {"error": "Incomplete audio body"})
            return

        model_id = (params.get("model", [TINYASR_DEFAULT_MODEL])[0] or TINYASR_DEFAULT_MODEL).strip()
        language = (params.get("lang", [TINYASR_DEFAULT_LANGUAGE])[0] or "").strip() or None
        suffix = audio_suffix_for_content_type(self.headers.get("Content-Type", ""))

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            if engine == "faster_whisper":
                wm = get_whisper_model("base")
                segments, _ = wm.transcribe(tmp_path, language=language)
                text = " ".join((seg.text or "").strip() for seg in segments).strip()
                self.send_json(200, {"text": text, "engine": "faster_whisper", "model": "base"})
            else:
                asr_model = get_asr_model(model_id)
                result = asr_model.transcribe(tmp_path, language=language)
                text = (getattr(result, "text", "") or "").strip()
                self.send_json(200, {"text": text, "engine": "tinyasr", "model": model_id})
        except Exception as exc:
            self.send_json(500, {"error": f"Transcription failed: {exc}"})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def do_POST(self):
        parsed = urlsplit(self.path)
        if parsed.path == "/api/transcribe/stream/start":
            self.handle_transcribe_stream_start()
            return
        if parsed.path == "/api/transcribe/stream/push":
            self.handle_transcribe_stream_push(parsed.query)
            return
        if parsed.path == "/api/transcribe/stream/finish":
            self.handle_transcribe_stream_finish(parsed.query, cancel=False)
            return
        if parsed.path == "/api/transcribe/stream/cancel":
            self.handle_transcribe_stream_finish(parsed.query, cancel=True)
            return
        if parsed.path == "/api/transcribe":
            self.handle_transcribe(parsed.query)
            return

        if parsed.path not in ("/api/chat", "/api/title"):
            self.send_json(404, {"error": "Not found"})
            return

        payload, body_err = self.read_json_object()
        if body_err:
            status_code, msg = body_err
            self.send_json(status_code, {"error": msg})
            return

        if parsed.path == "/api/title":
            self.handle_title(payload)
            return

        validated, val_err = validate_chat_payload(payload)
        if val_err:
            self.send_json(400, {"error": val_err})
            return

        ollama_payload = json.dumps(build_ollama_chat_request(validated)).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=ollama_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        headers_sent = False
        try:
            with urllib.request.urlopen(req, timeout=300) as upstream:
                headers_sent = True
                self.stream_upstream_response(upstream)
        except urllib.error.HTTPError as exc:
            if headers_sent:
                return
            err_body = exc.read().decode("utf-8", errors="replace")
            self.send_json(exc.code, {"error": f"Ollama error: {err_body}"})
        except Exception as exc:
            if headers_sent:
                return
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
    print("  Concive by Ramanujan")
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
