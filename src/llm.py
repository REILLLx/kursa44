"""Обгортка Gemini: rate limit, retry з backoff, дисковий кеш, облік токенів."""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import sqlite3
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

from src.config import get_secret, load_config, resolve

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """LLM недоступна (після всіх повторів)."""


class ModelUnavailableError(LLMError):
    pass


class QuotaExceededError(LLMError):
    """Вичерпано денну квоту — повторювати немає сенсу."""


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str | None = None


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})
    latency_ms: float = 0.0
    content: dict[str, Any] | None = None
    cached: bool = False


class RateLimiter:
    """Не більше rpm викликів за будь-які 60 секунд (потокобезпечно)."""

    def __init__(self, rpm: int) -> None:
        self.rpm = rpm
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            while True:
                now = time.monotonic()
                while self.calls and now - self.calls[0] >= 60:
                    self.calls.popleft()
                if len(self.calls) < self.rpm:
                    self.calls.append(now)
                    return
                time.sleep(60 - (now - self.calls[0]) + 0.05)


class DiskCache:
    def __init__(self, path: str) -> None:
        self.path = resolve(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute("CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, value TEXT)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def get(self, key: str) -> dict[str, Any] | None:
        con = self._connect()
        try:
            row = con.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        finally:
            con.close()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        con = self._connect()
        try:
            with con:
                con.execute("INSERT OR REPLACE INTO cache VALUES (?,?)",
                            (key, json.dumps(value, ensure_ascii=False)))
        finally:
            con.close()


_limiters: dict[tuple[str, int], RateLimiter] = {}


def _retry_delay(message: str) -> float | None:
    """Затримка, яку радить сервер у відповіді 429."""
    match = re.search(r"retry(?:Delay['\"]?: ['\"]| in )(\d+(?:\.\d+)?)", message)
    return float(match.group(1)) if match else None


class LLMClient:
    def __init__(self, cfg: dict[str, Any] | None = None, client: Any = None,
                 cache_enabled: bool | None = None) -> None:
        self.cfg = (cfg or load_config())["llm"]
        self._client = client
        enabled = self.cfg["cache_enabled"] if cache_enabled is None else cache_enabled
        self.cache = DiskCache(self.cfg["cache_path"]) if enabled else None
        self.totals = {"calls": 0, "cached_calls": 0, "input": 0, "output": 0}

    @property
    def client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=get_secret("GEMINI_API_KEY"),
                http_options=types.HttpOptions(timeout=int(self.cfg["timeout_s"] * 1000)),
            )
        return self._client

    def generate(self, messages: list[dict[str, Any]], system: str | None = None,
                 temperature: float | None = None, tools: list[dict[str, Any]] | None = None,
                 response_schema: dict[str, Any] | None = None, *, model: str | None = None,
                 seed: int | None = None, thinking_level: str | None = None,
                 use_cache: bool = True) -> LLMResult:
        """messages: {"role": "user"|"model", "content": str} | {"role": "model", "raw": ...}
        | {"role": "tool", "results": [{"name", "response", "id"}]}."""
        model = model or self.cfg["chat_model"]
        temperature = self.cfg["temperature"] if temperature is None else temperature
        request = {"model": model, "system": system, "messages": messages, "temperature": temperature,
                   "tools": tools, "schema": response_schema, "seed": seed, "thinking": thinking_level}
        key = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cache = self.cache if use_cache else None
        if cache and (stored := cache.get(key)):
            stored["tool_calls"] = [ToolCall(**c) for c in stored["tool_calls"]]
            result = LLMResult(**{**stored, "cached": True})
        else:
            result = self._call(request)
            if cache and (result.text or result.tool_calls):
                cache.put(key, asdict(result))
        self.totals["calls"] += 1
        self.totals["cached_calls"] += result.cached
        self.totals["input"] += result.usage["input"]
        self.totals["output"] += result.usage["output"]
        return result

    def _build(self, request: dict[str, Any]) -> tuple[list[Any], Any]:
        from google.genai import types

        contents = []
        for message in request["messages"]:
            if message["role"] == "tool":
                parts = [types.Part(function_response=types.FunctionResponse(
                    name=r["name"], response=r["response"], id=r.get("id")))
                    for r in message["results"]]
                contents.append(types.Content(role="user", parts=parts))
            elif message.get("raw"):
                contents.append(types.Content.model_validate_json(json.dumps(message["raw"])))
            else:
                contents.append(types.Content(role=message["role"],
                                              parts=[types.Part(text=message["content"])]))
        config: dict[str, Any] = {"system_instruction": request["system"],
                                  "temperature": request["temperature"], "seed": request["seed"]}
        if request["tools"]:
            config["tools"] = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["parameters"])
                for t in request["tools"]])]
        if request["schema"]:
            config["response_mime_type"] = "application/json"
            config["response_json_schema"] = request["schema"]
        if request["thinking"]:
            config["thinking_config"] = types.ThinkingConfig(thinking_level=request["thinking"])
        return contents, types.GenerateContentConfig(**config)

    def _call(self, request: dict[str, Any]) -> LLMResult:
        import httpx2
        from google.genai import errors

        contents, config = self._build(request)
        model = request["model"]
        rpm = self.cfg["rpm"]
        limiter = _limiters.setdefault((model, rpm), RateLimiter(rpm))
        retries = self.cfg["max_retries"]
        for attempt in range(retries + 1):
            limiter.wait()
            start = time.perf_counter()
            try:
                response = self.client.models.generate_content(model=model, contents=contents,
                                                               config=config)
                return self._parse(response, (time.perf_counter() - start) * 1000)
            except errors.APIError as exc:
                message = str(exc)
                if exc.code == 404:
                    raise ModelUnavailableError(
                        f"Модель {model} недоступна. Запустіть python scripts/check_models.py "
                        f"і виправте config.yaml. ({message[:200]})") from exc
                if exc.code == 429 and "PerDay" in message:
                    raise QuotaExceededError(f"Вичерпано денну квоту для {model}: {message[:300]}") from exc
                if exc.code != 429 and (exc.code or 0) < 500:
                    raise LLMError(f"Помилка Gemini {exc.code}: {message[:300]}") from exc
                error, delay = exc, _retry_delay(message)
            except httpx2.TransportError as exc:
                error, delay = exc, None
            if attempt == retries:
                raise LLMError(f"Gemini недоступний після {retries + 1} спроб: {str(error)[:300]}") from error
            backoff = min(self.cfg["backoff_base_s"] * 2 ** attempt, self.cfg["backoff_max_s"])
            pause = max(backoff, delay or 0) + random.uniform(0, 1)
            log.warning("Gemini: %s — повтор через %.0f с", str(error)[:120], pause)
            time.sleep(pause)
        raise AssertionError("unreachable")

    @staticmethod
    def _parse(response: Any, latency_ms: float) -> LLMResult:
        content = response.candidates[0].content if response.candidates else None
        texts, calls = [], []
        for part in (content.parts if content and content.parts else []):
            if part.function_call:
                calls.append(ToolCall(part.function_call.name, dict(part.function_call.args or {}),
                                      part.function_call.id))
            elif part.text and not part.thought:
                texts.append(part.text)
        meta = response.usage_metadata
        usage = {
            "input": (meta.prompt_token_count or 0) if meta else 0,
            "output": ((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)) if meta else 0,
        }
        dumped = content.model_dump(mode="json", exclude_none=True) if content else None
        return LLMResult("".join(texts).strip(), calls, usage, latency_ms, dumped)
