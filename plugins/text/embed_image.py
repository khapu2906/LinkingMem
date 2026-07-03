"""Image embedding — POST /embed/image.

Pipeline:
  1. Receive image_url (http/https or base64 data-URI)
  2. Call Vision LLM (OpenAI-compatible) to generate a descriptive caption
  3. Embed the caption with the same text model as /embed/text
  4. Return the vector in the shared vector space

Config env vars:
  IMAGE_CAPTION_MODEL   Vision model for captioning (default: gpt-4o-mini)
                        Must be a vision-capable model.
                        Examples: gpt-4o, gpt-4o-mini, llava (Ollama),
                                  gemini-2.5-flash-lite (via Gemini compat endpoint)
  OPENAI_BASE_URL       API base URL (inherited from llm.py)
  OPENAI_API_KEY        API key (inherited from llm.py)
"""

import base64
import logging
import os

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool

from .auth import verify_auth
from .embed import _EMBED_MODEL, _BATCH_SIZE, _encode_sem, get_embedder
from .llm import get_client, default_model
from .schemas import EmbedImageRequest, EmbedImageResponse

log = logging.getLogger(__name__)

router = APIRouter()

_IMAGE_CAPTION_MODEL: str = os.getenv(
    "IMAGE_CAPTION_MODEL",
    os.getenv("GENERATE_MODEL", default_model("generate")),
)

_CAPTION_SYSTEM = (
    "You are a precise image captioning assistant. "
    "Describe the image content in a single dense sentence focusing on entities, "
    "relationships, and key attributes. Be specific and factual. "
    "No preamble, no trailing punctuation variants — just the caption."
)

_MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB guard


_HTTP_HEADERS = {"User-Agent": "ai-graph-engine/0.3 (image-plugin; +https://github.com)"}


def _load_image_bytes(image_url: str) -> tuple[bytes, str]:
    """Return (raw_bytes, mime_type). Handles both http(s) and data URIs."""
    if image_url.startswith("data:"):
        header, _, data = image_url.partition(",")
        mime = header.split(";")[0].removeprefix("data:")
        return base64.b64decode(data), mime

    resp = httpx.get(image_url, follow_redirects=True, timeout=15, headers=_HTTP_HEADERS)
    resp.raise_for_status()
    content_type = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
    raw = resp.content
    if len(raw) > _MAX_IMAGE_BYTES:
        raise ValueError(f"image too large: {len(raw)} bytes (max {_MAX_IMAGE_BYTES})")
    return raw, content_type


def caption_image(image_url: str) -> str:
    """Generate a text caption for the image using the configured Vision LLM."""
    client = get_client()
    log.info("captioning image via model=%s", _IMAGE_CAPTION_MODEL)

    if image_url.startswith("http"):
        content = [{"type": "image_url", "image_url": {"url": image_url}}]
    else:
        raw, mime = _load_image_bytes(image_url)
        b64 = base64.b64encode(raw).decode()
        content = [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]

    content.append({"type": "text", "text": "Describe this image in one dense sentence."})
    resp = client.chat.completions.create(
        model=_IMAGE_CAPTION_MODEL,
        messages=[
            {"role": "system", "content": _CAPTION_SYSTEM},
            {"role": "user",   "content": content},
        ],
        max_tokens=200,
    )
    return resp.choices[0].message.content.strip()


@router.post("/embed/image", response_model=EmbedImageResponse)
async def embed_image(req: EmbedImageRequest, _: None = Depends(verify_auth)):
    if not req.image_url:
        raise HTTPException(400, "image_url is required")

    try:
        caption = await run_in_threadpool(caption_image, req.image_url)
    except Exception as e:
        log.error("image caption error: %s", e)
        raise HTTPException(500, f"captioning failed: {e}")

    log.info("image caption: %s", caption[:120])

    try:
        async with _encode_sem:
            vecs = await run_in_threadpool(
                get_embedder().encode,
                [caption],
                normalize_embeddings=True,
                batch_size=_BATCH_SIZE,
                show_progress_bar=False,
            )
    except Exception as e:
        log.error("embed error after caption: %s", e)
        raise HTTPException(500, f"embed failed: {e}")

    vector = vecs[0].tolist()
    return EmbedImageResponse(
        vector=vector,
        dim=len(vector),
        caption=caption,
        model=_IMAGE_CAPTION_MODEL,
    )
