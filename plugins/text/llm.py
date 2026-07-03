"""LLM generation via OpenAI-compatible API.

Supports any provider that exposes the OpenAI chat completions interface:
  - OpenAI              (OPENAI_BASE_URL=https://api.openai.com/v1)
  - Ollama              (OPENAI_BASE_URL=http://localhost:11434/v1)
  - Gemini compat       (OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/)
  - Groq, LM Studio, vLLM, any other OpenAI-compatible endpoint

Config env vars:
  OPENAI_BASE_URL      API base URL (default: https://api.openai.com/v1)
  OPENAI_API_KEY       API key
  EXTRACT_MODEL        model for entity extraction  (default: gpt-4o-mini)
  GENERATE_MODEL       model for answer generation  (default: gpt-4o-mini)
  LLM_MAX_CONCURRENCY  max concurrent LLM calls     (default: 8)
"""

import asyncio
import os
import logging
import threading

log = logging.getLogger(__name__)

LLM_MAX_CONCURRENCY: int = int(os.getenv("LLM_MAX_CONCURRENCY", "8"))
llm_sem = asyncio.Semaphore(LLM_MAX_CONCURRENCY)

_OPENAI_BASE_URL: str | None = os.getenv("OPENAI_BASE_URL") or None
_OPENAI_API_KEY:  str        = os.getenv("OPENAI_API_KEY", "")

_client      = None
_client_lock = threading.Lock()


def get_client():
    """Return a lazily-initialised OpenAI-compatible client."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                from openai import OpenAI
                if not _OPENAI_API_KEY:
                    raise RuntimeError("OPENAI_API_KEY is not set")
                log.info("LLM client: base_url=%s",
                         _OPENAI_BASE_URL or "https://api.openai.com/v1")
                _client = OpenAI(api_key=_OPENAI_API_KEY, base_url=_OPENAI_BASE_URL)
    return _client


def default_model(purpose: str) -> str:
    """Return the default model for a given purpose.

    purpose: "extract" | "generate"
    Reads EXTRACT_MODEL / GENERATE_MODEL env vars, falling back to gpt-4o-mini.
    """
    if purpose == "extract":
        return os.getenv("EXTRACT_MODEL", "gpt-4o-mini")
    return os.getenv("GENERATE_MODEL", "gpt-4o-mini")


def llm_generate(
    prompt: str,
    model: str,
    system: str | None = None,
    max_tokens: int = 2000,
) -> str:
    """Generate text using the configured OpenAI-compatible endpoint."""
    client = get_client()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    resp = client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens
    )
    return resp.choices[0].message.content.strip()
