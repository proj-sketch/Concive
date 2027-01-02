"""Resource-aware Ollama client (enforces single active model on 8 GB RAM / 2 GB VRAM)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx

from backend.app.core.config import Settings


class ResourceAwareOllamaClient:
    """Async Ollama client that avoids keeping multiple models resident in memory."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.base_url = settings.ollama_base_url.rstrip("/")
        self._active_model: Optional[str] = None
        self._lock = asyncio.Lock()
        self._details_cache: Dict[str, Tuple[List[str], Dict[str, Any]]] = {}

    @property
    def active_model(self) -> Optional[str]:
        return self._active_model

    async def list_models(self, timeout: float = 4.0) -> Tuple[bool, List[str]]:
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
            models = [m.get("name") for m in (data.get("models") or []) if m.get("name")]
            return True, models
        except Exception:
            return False, []

    async def fetch_model_details(self, model_name: str, timeout: float = 4.0) -> Tuple[List[str], Dict[str, Any]]:
        if model_name in self._details_cache:
            return self._details_cache[model_name]
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self.base_url}/api/show", json={"name": model_name})
                resp.raise_for_status()
                data = resp.json()
        except Exception:
            return [], {"provider": "ollama", "thinking_mode": "none", "thinking_values": [], "supports_web_tool": False}

        caps = data.get("capabilities") or []
        caps_list = [str(c).lower() for c in caps] if isinstance(caps, list) else []
        model_info = data.get("model_info") if isinstance(data.get("model_info"), dict) else {}
        thinking_obj = data.get("thinking") or model_info.get("thinking")
        has_think_cap = "thinking" in caps_list
        name_l = model_name.lower()

        if isinstance(thinking_obj, dict) and thinking_obj.get("values"):
            vals = [str(v).lower() for v in thinking_obj["values"]]
            if set(vals) >= {"low", "medium", "high"}:
                meta = {"provider": "ollama", "thinking_mode": "effort", "thinking_values": vals}
            else:
                meta = {"provider": "ollama", "thinking_mode": "toggle", "thinking_values": vals}
        elif "lfm2.5-thinking" in name_l:
            meta = {"provider": "ollama", "thinking_mode": "always", "thinking_values": ["default"]}
        elif has_think_cap:
            meta = {"provider": "ollama", "thinking_mode": "toggle", "thinking_values": ["none", "default"]}
        else:
            meta = {"provider": "ollama", "thinking_mode": "none", "thinking_values": []}
        meta["supports_web_tool"] = False
        self._details_cache[model_name] = (caps_list, meta)
        return caps_list, meta

    async def unload_model(self, model_name: str, timeout: float = 5.0) -> bool:
        if not model_name:
            return False
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                await client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": model_name, "prompt": "", "keep_alive": 0, "stream": False},
                )
            if self._active_model == model_name:
                self._active_model = None
            return True
        except Exception:
            return False

    async def prepare_model(self, model_name: str) -> Optional[str]:
        """Evict any previously loaded local model before loading a different one."""
        async with self._lock:
            evicted = None
            if (
                self.settings.enforce_single_model
                and self._active_model
                and self._active_model != model_name
            ):
                prev = self._active_model
                await self.unload_model(prev)
                evicted = prev
            self._active_model = model_name
            return evicted

    async def chat_once(
        self,
        model: str,
        messages: List[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
        think: Optional[Any] = None,
        timeout: float = 45.0,
    ) -> str:
        await self.prepare_model(model)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.settings.ollama_keep_alive,
            "options": options or {"temperature": 0.0, "num_predict": 220, "num_ctx": 2048},
        }
        if think is not None:
            payload["think"] = think
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(((data.get("message") or {}).get("content")) or "")

    async def stream_chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
        think: Optional[Any] = None,
        timeout: float = 300.0,
    ) -> AsyncIterator[Dict[str, Any]]:
        await self.prepare_model(model)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.settings.ollama_keep_alive,
            "options": options or {"temperature": 0.2, "num_predict": 900, "num_ctx": 3584},
        }
        if think is not None:
            payload["think"] = think
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0)) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        yield json.loads(raw)
                    except json.JSONDecodeError:
                        continue
