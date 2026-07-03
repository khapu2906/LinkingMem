"""Image plugin server — entry point.

Handles image storage (local disk) and image embedding for the AI Graph Engine.

Run (from the plugins/ directory — the image package needs plugins/ on
sys.path, see pyproject.toml's pythonpath setting):
    cd plugins && uv run uvicorn image.main:app --host 0.0.0.0 --port 8002 --reload

Endpoints:
  POST /store            save image to local disk, return stable URL
  GET  /images/{file}    serve stored image
  POST /embed/image      embed image (CLIP or caption mode)
  GET  /health
  GET  /info

Config env vars:
  IMAGE_EMBED_BACKEND    "caption" | "clip"            (default: caption)
  IMAGE_LOCAL_DIR        where to store files           (default: ./data/images)
  IMAGE_SERVE_BASE_URL   base URL for /images/          (default: http://localhost:8002)
  EMBED_MODEL            embedding model                (caption default: all-MiniLM-L6-v2, clip default: clip-ViT-B-32)
  IMAGE_CAPTION_MODEL    vision LLM for caption mode    (default: $GENERATE_MODEL, else gpt-4o-mini)
  PLUGIN_AUTH_TOKEN      optional Bearer auth
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .auth import PLUGIN_AUTH_TOKEN
from .embed import (
    _IMAGE_EMBED_BACKEND,
    _CLIP_MODEL_NAME,
    _EMBED_MODEL_NAME,
    _IMAGE_CAPTION_MODEL,
    warmup,
)
from .embed import router as embed_router
from .store import _LOCAL_DIR, _SERVE_BASE
from .store import router as store_router

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    warmup()
    yield


app = FastAPI(title="AI Graph Engine — Image Plugin", lifespan=lifespan)

app.include_router(store_router)
app.include_router(embed_router)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    embed_backend = _IMAGE_EMBED_BACKEND
    if embed_backend == "clip":
        embed_info = {"embed_backend": "clip", "embed_model": _CLIP_MODEL_NAME}
    else:
        embed_info = {
            "embed_backend":        "caption",
            "embed_model":          _EMBED_MODEL_NAME,
            "image_caption_model":  _IMAGE_CAPTION_MODEL,
        }
    return {
        "name":             "image-plugin",
        "version":          "0.1.0",
        "capabilities":     ["store", "embed/image"],
        "storage_backend":  "local",
        "local_dir":        str(_LOCAL_DIR),
        "serve_base_url":   _SERVE_BASE,
        "auth_enabled":     bool(PLUGIN_AUTH_TOKEN),
        **embed_info,
    }
