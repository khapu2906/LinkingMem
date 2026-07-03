# syntax=docker/dockerfile:1
# AI Graph Engine — Image Plugin (standalone HTTP image)
# Used by docker-compose HTTP mode (two-container deployment).
#
# Two embedding backends at runtime, controlled by IMAGE_EMBED_BACKEND:
#   caption (default) — Vision LLM captions the image, then EMBED_MODEL embeds the caption
#   clip               — CLIP image encoder embeds pixels directly, no LLM call
# EMBED_MODEL must match the text plugin's EMBED_MODEL for cross-modal search —
# set both to clip-ViT-B-32 when running in clip mode.

FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

WORKDIR /app

# Install deps from lock file — source not copied yet so this layer is cached.
COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy plugin source as the `image` package so `image.main:app` is importable.
COPY . image/

# Pre-download the embedding model so runtime startup is instant.
# Override at build time: --build-arg EMBED_MODEL=clip-ViT-B-32
ARG EMBED_MODEL=all-MiniLM-L6-v2
RUN EMBED_MODEL=${EMBED_MODEL} uv run python -c \
    "import os; from sentence_transformers import SentenceTransformer; \
     SentenceTransformer(os.environ['EMBED_MODEL'])"

EXPOSE 8002

ENV IMAGE_EMBED_BACKEND=caption \
    EMBED_MODEL=all-MiniLM-L6-v2 \
    EMBED_WARMUP=1 \
    IMAGE_LOCAL_DIR=/data/images \
    IMAGE_SERVE_BASE_URL=http://localhost:8002

HEALTHCHECK --interval=5s --timeout=3s --retries=12 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')"

ENTRYPOINT ["uv", "run", "uvicorn", "image.main:app", \
            "--host", "0.0.0.0", "--port", "8002", "--workers", "1"]
