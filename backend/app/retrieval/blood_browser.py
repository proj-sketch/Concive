"""Optional Blood Browser CLI provider isolated inside backend/app/retrieval/.

Uses only the officially documented Blood Browser CLI subcommands:
  - blood-browser markdown --main-only [--wait-until <state>] <url>
  - blood-browser text [--wait-until <state>] <url>
  - blood-browser html [--wait-until <state>] <url>

Important documented gotcha (dev.to / GitHub issues): Blood Browser may exit 0
even when a page times out or prints "gave up waiting for the page to load".
This wrapper always validates stdout length and scans stderr/stdout for load
failure markers instead of trusting returncode == 0 alone.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from typing import Dict, Optional, Tuple

from backend.app.core.config import Settings, read_dotenv_value
from backend.app.core.security import sanitize_untrusted_text, validate_public_url

_SENSITIVE_ENV_ALLOWLIST = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "HOME",
    "COMSPEC",
    "PATHEXT",
    "SYSTEMDRIVE",
)

_LOAD_FAILURE_RE = re.compile(
    r"(?:gave up waiting for the page to load|navigation failed|failed to fetch|"
    r"connection refused|tls handshake|certificate verify failed|timed out loading)",
    re.I,
)

_JS_SHELL_MARKER_RE = re.compile(
    r"(?:you need to enable javascript|please enable javascript|javascript is required|"
    r"enable javascript to run this app|<div[^>]+id=[\"'](?:root|app|__next|__nuxt)[\"'][^>]*>\s*</div>)",
    re.I,
)


def looks_like_js_shell(raw_html: str) -> bool:
    """Heuristically detect client-side SPA shells where static HTML lacks real content."""
    if not raw_html:
        return True
    if _JS_SHELL_MARKER_RE.search(raw_html):
        # Confirm stripped text is actually sparse (avoid flagging normal SSR pages that mention noscript).
        body_text = re.sub(r"<script[\s\S]*?</script>", " ", raw_html, flags=re.I)
        body_text = re.sub(r"<style[\s\S]*?</style>", " ", body_text, flags=re.I)
        body_text = re.sub(r"<[^>]+>", " ", body_text)
        body_text = re.sub(r"\s+", " ", body_text).strip()
        if len(body_text) < 280:
            return True
    script_count = len(re.findall(r"<script\b", raw_html, flags=re.I))
    body_text = re.sub(r"<script[\s\S]*?</script>", " ", raw_html, flags=re.I)
    body_text = re.sub(r"<style[\s\S]*?</style>", " ", body_text, flags=re.I)
    body_text = re.sub(r"<[^>]+>", " ", body_text)
    body_text = re.sub(r"\s+", " ", body_text).strip()
    return script_count >= 3 and len(body_text) < 120


def sanitized_subprocess_env() -> Dict[str, str]:
    """Strip .env API keys and secrets before spawning an unsigned external CLI."""
    env = {k: os.environ[k] for k in _SENSITIVE_ENV_ALLOWLIST if k in os.environ}
    env["BLOOD_BROWSER_NO_UPDATE_NOTIFIER"] = "1"
    return env


def find_blood_browser_binary(override_path: str = "") -> str:
    override = (override_path or os.environ.get("BLOOD_BROWSER_PATH") or read_dotenv_value("BLOOD_BROWSER_PATH")).strip()
    if override and os.path.isfile(override):
        return override
    on_path = shutil.which("blood-browser")
    if on_path:
        return on_path
    local_app = os.environ.get("LOCALAPPDATA") or ""
    if local_app:
        win_default = os.path.join(local_app, "Programs", "Blood Browser", "blood-browser.exe")
        if os.path.isfile(win_default):
            return win_default
    return ""


def is_blood_browser_env_enabled() -> bool:
    raw = (os.environ.get("BLOOD_BROWSER_ENABLED") or read_dotenv_value("BLOOD_BROWSER_ENABLED")).strip().lower()
    return raw in ("1", "true", "yes", "on")


class BloodBrowserProvider:
    """Optional, isolated async CLI wrapper for Blood Browser."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._sem = asyncio.Semaphore(max(1, settings.blood_browser_max_concurrency))
        self.calls: int = 0
        self.successes: int = 0
        self.failures: int = 0
        self.last_error: Optional[str] = None

    def get_binary_path(self) -> str:
        return find_blood_browser_binary(self.settings.blood_browser_path)

    def is_available(self) -> bool:
        return bool(self.get_binary_path())

    def get_status(self) -> Dict[str, object]:
        binary = self.get_binary_path()
        return {
            "installed": bool(binary),
            "enabled_by_env": bool(self.settings.blood_browser_enabled or is_blood_browser_env_enabled()),
            "path": binary,
            "mode": "cli",
            "max_concurrency": self.settings.blood_browser_max_concurrency,
            "timeout_sec": self.settings.blood_browser_timeout_sec,
            "wait_until": self.settings.blood_browser_wait_until,
            "calls": self.calls,
            "successes": self.successes,
            "failures": self.failures,
            "last_error": self.last_error,
            "source_of_truth": "backend.app.retrieval.blood_browser",
            "js_rendering_verified": False,
        }

    def build_command(self, binary: str, subcommand: str, url: str, main_only: bool = True, wait_for: str = "") -> list[str]:
        if subcommand not in ("markdown", "text", "html"):
            raise ValueError(f"Unsupported Blood Browser subcommand: {subcommand}")
        cmd = [binary, subcommand]
        if subcommand == "markdown" and main_only:
            cmd.append("--main-only")
        if self.settings.blood_browser_wait_until:
            cmd.extend(["--wait-until", self.settings.blood_browser_wait_until])
        if wait_for:
            cmd.extend(["--wait-for", wait_for])
        cmd.append(url)
        return cmd

    async def _run_once(self, cmd: list[str]) -> Tuple[str, str]:
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=sanitized_subprocess_env(),
            )
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.settings.blood_browser_timeout_sec,
            )
        except asyncio.TimeoutError:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
            return "", "timeout"
        except asyncio.CancelledError:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
            raise
        except OSError as exc:
            return "", f"os_error:{exc}"

        stdout = (stdout_b or b"").decode("utf-8", errors="replace").strip()
        stderr = (stderr_b or b"").decode("utf-8", errors="replace").strip()

        if proc.returncode != 0:
            return "", f"exit_{proc.returncode}:{stderr[:180]}"
        # Handle Blood Browser's documented exit-code-0 timeout/warning gotcha.
        if stderr and _LOAD_FAILURE_RE.search(stderr):
            return "", f"load_warning:{stderr[:180]}"
        if not stdout or _LOAD_FAILURE_RE.search(stdout[:240]):
            return "", "empty_or_load_failure"
        return stdout, "ok"

    async def fetch_page(
        self,
        url: str,
        subcommand: str = "markdown",
        main_only: bool = True,
        wait_for: str = "",
        max_chars: Optional[int] = None,
    ) -> Tuple[str, str, bool]:
        """Fetch and sanitize a public HTTPS page using Blood Browser CLI.

        Returns (sanitized_content, status, injection_flagged).
        """
        binary = self.get_binary_path()
        if not binary:
            return "", "not_installed", False

        ok, reason = validate_public_url(url, allow_http=False)
        if not ok:
            self.last_error = f"blocked_url:{reason}"
            return "", "blocked_url", False

        cmd = self.build_command(binary, subcommand, url, main_only=main_only, wait_for=wait_for)
        limit = max_chars or self.settings.max_extracted_chars
        attempts = max(1, 1 + self.settings.blood_browser_retries)

        async with self._sem:
            self.calls += 1
            last_status = "failed"
            for attempt in range(attempts):
                raw_out, status = await self._run_once(cmd)
                if status == "ok":
                    cleaned, flagged = sanitize_untrusted_text(raw_out, max_chars=limit)
                    if len(cleaned) < 80:
                        last_status = "empty_extraction"
                    else:
                        self.successes += 1
                        self.last_error = None
                        return cleaned, "ok", flagged
                else:
                    last_status = status
                if attempt + 1 < attempts and last_status not in ("blocked_url", "not_installed"):
                    await asyncio.sleep(0.25)

            self.failures += 1
            self.last_error = last_status
            return "", last_status, False
