"""Chat models used by `Memory.learn` for fact extraction and conflict resolution.

Any object with ``name`` and ``complete(system, user, *, max_tokens)`` works.
Recall never calls an LLM; only ``learn`` does.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLM(Protocol):
    @property
    def name(self) -> str: ...

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> str: ...


class FunctionLLM:
    """Wrap a plain function ``fn(system, user) -> str`` (tests, custom clients)."""

    def __init__(self, fn: Callable[[str, str], str], name: str = "custom") -> None:
        self._fn, self._name = fn, name

    @property
    def name(self) -> str:
        return self._name

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> str:
        return self._fn(system, user)


class OpenAICompatibleLLM:
    """Any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI, OpenRouter,
    vLLM, Ollama, LiteLLM, …), stdlib only — no extra dependency.

    ``base_url`` / ``api_key`` default to ``OPENAI_BASE_URL`` (else
    ``https://api.openai.com/v1``) / ``OPENAI_API_KEY``.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 120.0,
        max_retries: int = 5,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self._model = model
        self._base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self._temperature, self._timeout = temperature, timeout
        self._max_retries, self._extra = max_retries, dict(extra_body or {})

    @property
    def name(self) -> str:
        return f"openai-compatible:{self._model}"

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> str:
        body = {
            "model": self._model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": self._temperature,
            "stream": False,
            **self._extra,
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        data, delay, err = json.dumps(body).encode(), 2.0, ""
        for _ in range(self._max_retries + 1):
            req = urllib.request.Request(f"{self._base_url}/chat/completions", data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as r:
                    resp = json.loads(r.read())
                if "choices" in resp:
                    return (resp["choices"][0]["message"].get("content") or "").strip()
                err = str(resp.get("error", resp))
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code not in (408, 409, 429) and e.code < 500:
                    raise RuntimeError(err) from e
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if retry_after and retry_after.isdigit():
                    time.sleep(min(float(retry_after), 300.0))
                    continue
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                err = repr(e)
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
        raise RuntimeError(f"LLM request failed after retries: {err}")


class AnthropicLLM:
    """Claude via the Anthropic SDK (``pip install 'linkingmem-agent[anthropic]'``;
    uses ``ANTHROPIC_API_KEY``). Haiku is plenty for extraction."""

    def __init__(self, model: str = "claude-haiku-5-5", *, client: Any = None, temperature: float = 0.0) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover - optional extra
                raise ImportError("AnthropicLLM needs: pip install 'linkingmem-agent[anthropic]'") from e
            client = anthropic.Anthropic()
        self._client, self._model, self._temperature = client, model, temperature

    @property
    def name(self) -> str:
        return f"anthropic:{self._model}"

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> str:
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            temperature=self._temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(getattr(b, "text", "") for b in msg.content).strip()


def parse_json(text: str) -> Any:
    """Parse the first JSON object in a model reply (tolerates ``` fences and chatter)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = ch == "\\" and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise ValueError(f"no JSON object in model reply: {text[:200]!r}")
