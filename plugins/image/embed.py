"""Image embedding — POST /embed/image.

Two backends controlled by IMAGE_EMBED_BACKEND env var:

  caption (default)
    Pipeline: load image → Vision LLM caption (OpenAI-compatible) → text embed
    Same model as text plugin → same vector space, cross-modal text search works.
    Dim: matches EMBED_MODEL (default all-MiniLM-L6-v2 → 384).

  clip
    Pipeline: load image → CLIP image encoder → unit-normalised vector.
    No LLM, no API key. True visual similarity — image-to-image search works.
    Dim: 512 (clip-ViT-B-32).
    NOTE: for cross-modal text+image search, the text plugin must also use
    EMBED_MODEL=clip-ViT-B-32. Changing dim requires clearing data/ and re-ingesting.

Config env vars:
  IMAGE_EMBED_BACKEND   "caption" | "clip"             (default: caption)
  EMBED_MODEL           sentence-transformers model
                          caption mode default: all-MiniLM-L6-v2
                          clip    mode default: clip-ViT-B-32
  IMAGE_CAPTION_MODEL   vision model  (caption mode only, default: gpt-4o-mini)
  OPENAI_BASE_URL       API base URL  (caption mode only)
  OPENAI_API_KEY        API key       (caption mode only)
  EMBED_BACKEND         "torch" | "onnx"               (caption mode only, default: torch)
  EMBED_BATCH_SIZE      sentences per batch             (caption mode only, default: 32)
  EMBED_MAX_CONCURRENCY max concurrent encode calls     (caption mode only, default: 4)
"""

import asyncio
import base64
import io
import logging
import os
import threading

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool

from .auth import verify_auth
from .schemas import EmbedRequest, EmbedResponse

log = logging.getLogger(__name__)
router = APIRouter()

# ── backend selection ─────────────────────────────────────────────────────────

_IMAGE_EMBED_BACKEND: str = os.getenv("IMAGE_EMBED_BACKEND", "caption").lower()

if _IMAGE_EMBED_BACKEND not in ("caption", "clip"):
    raise ValueError(
        f"IMAGE_EMBED_BACKEND must be 'caption' or 'clip', got '{_IMAGE_EMBED_BACKEND}'"
    )

log.info("image plugin: embed backend = %s", _IMAGE_EMBED_BACKEND)

# ── shared image loader ───────────────────────────────────────────────────────

_MAX_IMAGE_BYTES = 20 * 1024 * 1024


_HTTP_HEADERS = {"User-Agent": "ai-graph-engine/0.3 (image-plugin; +https://github.com)"}


def _load_image(image_url: str) -> tuple[bytes, str]:
    """Return (raw_bytes, mime_type). Handles http(s) and data-URIs."""
    if image_url.startswith("data:"):
        header, _, data = image_url.partition(",")
        mime = header.split(";")[0].removeprefix("data:").strip()
        return base64.b64decode(data), mime or "image/jpeg"
    resp = httpx.get(image_url, follow_redirects=True, timeout=20, headers=_HTTP_HEADERS)
    resp.raise_for_status()
    mime = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
    raw  = resp.content
    if len(raw) > _MAX_IMAGE_BYTES:
        raise ValueError(f"image too large: {len(raw)} bytes")
    return raw, mime


# ── CLIP backend ──────────────────────────────────────────────────────────────

_CLIP_MODEL_NAME: str = os.getenv("EMBED_MODEL", "clip-ViT-B-32") \
    if _IMAGE_EMBED_BACKEND == "clip" else ""

_clip_embedder      = None
_clip_embedder_lock = threading.Lock()


def get_clip_embedder():
    global _clip_embedder
    if _clip_embedder is None:
        with _clip_embedder_lock:
            if _clip_embedder is None:
                from sentence_transformers import SentenceTransformer
                _clip_embedder = SentenceTransformer(_CLIP_MODEL_NAME)
                dim = _clip_embedder.get_sentence_embedding_dimension()
                log.info("image plugin [clip]: model loaded (%s, dim=%s)",
                         _CLIP_MODEL_NAME, dim or "unknown")
    return _clip_embedder


def _embed_clip(image_url: str) -> list[float]:
    """Load image, encode with CLIP image encoder. Returns unit-normalised vector."""
    from PIL import Image
    import numpy as np

    raw, _ = _load_image(image_url)
    img    = Image.open(io.BytesIO(raw)).convert("RGB")
    vec    = get_clip_embedder().encode(img, normalize_embeddings=True, show_progress_bar=False)
    arr    = np.array(vec)
    if arr.ndim == 2:
        arr = arr[0]
    return arr.tolist()


# ── caption backend ───────────────────────────────────────────────────────────

_IMAGE_CAPTION_MODEL: str = os.getenv("IMAGE_CAPTION_MODEL",
                                       os.getenv("GENERATE_MODEL", "gpt-4o-mini"))
_EMBED_MODEL_NAME: str = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2") \
    if _IMAGE_EMBED_BACKEND == "caption" else ""
_EMBED_BACKEND   = os.getenv("EMBED_BACKEND",        "torch")
_BATCH_SIZE      = int(os.getenv("EMBED_BATCH_SIZE",  "32"))
_MAX_CONCURRENCY = int(os.getenv("EMBED_MAX_CONCURRENCY", "4"))

_encode_sem         = asyncio.Semaphore(_MAX_CONCURRENCY)
_text_embedder      = None
_text_embedder_lock = threading.Lock()


def get_text_embedder():
    global _text_embedder
    if _text_embedder is None:
        with _text_embedder_lock:
            if _text_embedder is None:
                from sentence_transformers import SentenceTransformer
                kwargs: dict = {}
                if _EMBED_BACKEND == "onnx":
                    kwargs["backend"] = "onnx"
                _text_embedder = SentenceTransformer(_EMBED_MODEL_NAME, **kwargs)
                log.info("image plugin [caption]: text embed model loaded (%s)", _EMBED_MODEL_NAME)
    return _text_embedder


# ── OpenAI-compatible LLM client ─────────────────────────────────────────────

_llm_client      = None
_llm_client_lock = threading.Lock()


def _get_llm_client():
    global _llm_client
    if _llm_client is None:
        with _llm_client_lock:
            if _llm_client is None:
                from openai import OpenAI
                api_key  = os.getenv("OPENAI_API_KEY", "")
                base_url = os.getenv("OPENAI_BASE_URL") or None
                if not api_key:
                    raise RuntimeError("OPENAI_API_KEY is not set")
                log.info("image plugin [caption]: LLM client base_url=%s",
                         base_url or "https://api.openai.com/v1")
                _llm_client = OpenAI(api_key=api_key, base_url=base_url)
    return _llm_client


_CAPTION_SYSTEM = (
    "You are a precise image captioning assistant. "
    "Describe the image content in a single dense sentence focusing on entities, "
    "relationships, and key attributes. Be specific and factual. "
    "Output only the caption — no preamble, no explanation."
)


def _caption(image_url: str) -> str:
    client = _get_llm_client()
    log.info("captioning via model=%s", _IMAGE_CAPTION_MODEL)

    if image_url.startswith("http"):
        content = [{"type": "image_url", "image_url": {"url": image_url}}]
    else:
        raw, mime = _load_image(image_url)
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


# ── warmup ────────────────────────────────────────────────────────────────────

def warmup() -> None:
    if os.getenv("EMBED_WARMUP", "1") == "0":
        return
    if _IMAGE_EMBED_BACKEND == "clip":
        log.info("image plugin [clip]: warming up CLIP model…")
        from PIL import Image
        import numpy as np
        dummy = Image.fromarray(np.zeros((224, 224, 3), dtype="uint8"))
        get_clip_embedder().encode(dummy, normalize_embeddings=True)
        log.info("image plugin [clip]: ready")
    else:
        log.info("image plugin [caption]: warming up text embed model…")
        get_text_embedder().encode(["warmup"], normalize_embeddings=True, batch_size=1)
        log.info("image plugin [caption]: ready")


# ── endpoint ──────────────────────────────────────────────────────────────────

@router.post("/embed/image", response_model=EmbedResponse)
async def embed_image(req: EmbedRequest, _: None = Depends(verify_auth)):
    if not req.image_url:
        raise HTTPException(400, "image_url is required")

    # ── CLIP path ─────────────────────────────────────────────────────────────
    if _IMAGE_EMBED_BACKEND == "clip":
        try:
            vector = await run_in_threadpool(_embed_clip, req.image_url)
        except Exception as e:
            log.error("CLIP embed error: %s", e)
            raise HTTPException(500, f"CLIP embed failed: {e}")
        return EmbedResponse(vector=vector, dim=len(vector), caption="", model=_CLIP_MODEL_NAME)

    # ── caption path (default) ────────────────────────────────────────────────
    try:
        caption = await run_in_threadpool(_caption, req.image_url)
    except Exception as e:
        log.error("caption error: %s", e)
        raise HTTPException(500, f"captioning failed: {e}")

    log.info("caption: %.120s", caption)

    try:
        async with _encode_sem:
            vecs = await run_in_threadpool(
                get_text_embedder().encode,
                [caption],
                normalize_embeddings=True,
                batch_size=_BATCH_SIZE,
                show_progress_bar=False,
            )
    except Exception as e:
        log.error("embed error: %s", e)
        raise HTTPException(500, f"embed failed: {e}")

    vector = vecs[0].tolist()
    return EmbedResponse(vector=vector, dim=len(vector), caption=caption, model=_IMAGE_CAPTION_MODEL)
