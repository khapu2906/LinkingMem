
<div align="center">
  <img src="https://github.com/khapu2906/LinkingMem/blob/main/assets/logo.png?raw=true" alt="LinkingMem" width="200" />
</div>

# LinkingMem — Graph-native RAG Engine

A high-performance Rust + Python engine for graph-based RAG, unifying vector search, graph traversal, and LLM reasoning in a single system.

```
Query → Embedding → HNSW retrieval → Graph expansion (BFS) → Ranking → LLM answer
```

LinkingMem combines vector search and graph traversal in one tightly integrated pipeline, enabling fast multi-hop reasoning, efficient memory usage, and production-ready scalability.

---

## Architecture

```
plugins/                    ← Python (all AI work)
  text/                       text plugin — standalone uv project
    main.py                     FastAPI: /embed /embed/image /extract /generate /reason
    embed.py                    SentenceTransformers + ONNX backend option
    embed_image.py               Vision LLM caption → text embed (image queries via port 8001)
    extract.py                  LLM entity extraction
    generate.py                 LLM answer generation
    reason.py                   Multi-hop reasoning (/reason)
    llm.py                      OpenAI-compatible LLM client (OpenAI, Ollama, Gemini compat, Groq, etc.)
    schemas.py                  Pydantic models incl. LlmHints
    auth.py                     Bearer token auth (skipped for unix socket)
    pyproject.toml              uv-managed dependencies + dev extras
  image/                      image plugin — standalone uv project, port 8002
    main.py                     FastAPI: /store /images/{file} /embed/image
    embed.py                    Two backends via IMAGE_EMBED_BACKEND: "caption" (Vision LLM,
                                 shares vector space with text plugin) or "clip" (CLIP image
                                 encoder — no LLM call, true visual similarity, 512-dim)
    store.py                    Content-addressed local disk storage (SHA-256)

core/                       ← Rust (all compute)
  src/
    main.rs                   axum HTTP server  :8000
    app_state.rs              AppState bootstrap + hot-swap merge
    config.rs                 unified config (plugins.toml + env vars)
    entity_resolution.rs      embedding-based entity deduplication
    query.rs                  QueryEngine — full pipeline + result cache
    delta.rs                  LSM-style delta store + WAL  (fs2 file locking)
    cache.rs                  moka concurrent EmbedCache
    plugin.rs                 HTTP/Unix-socket client Rust→Python  (LlmHints)
    metrics.rs                Prometheus-compatible metrics
    graph/
      csr.rs                  CsrGraph — bidirectional CSR, BFS
      builder.rs              load/save binary + JSON ingest
    vector/
      store.rs                mmap VectorStore (zero-copy)
      hnsw.rs                 HNSW index (instant-distance)
    api/
      handlers/
        query.rs              POST /query  /query/text  /query/vector  /query/node  /query/multihop
        ingest.rs             POST /ingest/text  POST /ingest/json
        admin.rs              GET /health  /metrics  /graph/stats  /nodes  /nodes/:id
      dto/
        query.rs              QueryReq + ResponseProfile + QueryResponse + LlmHints
        ingest.rs             IngestTextReq + IngestJsonReq + IngestResponse
      error.rs                ApiError — unified error type
    middleware/auth.rs        API key auth + token-bucket rate limiter
    bin/ingest.rs             one-time data prep CLI

data/                       ← binary artefacts (git-ignored)
  nodes.json
  edges.bin
  edge_types.json
  vectors.bin
  delta.wal                   crash-recovery log

plugins.toml                ← plugin endpoint + query pipeline config
.env.example                ← all environment variables with defaults
```

---

## Quickstart

### 1. Prerequisites

```bash
# Rust 1.80+
curl https://sh.rustup.rs | sh

# Python 3.11+ with uv
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Configure

```bash
cp .env.example .env
# edit .env — set OPENAI_API_KEY at minimum (works with OpenAI, Ollama, Gemini
# compat, Groq, etc. — see OPENAI_BASE_URL in .env.example)
```

Plugin endpoints and query pipeline defaults are in `plugins.toml`.

`.env` is not auto-loaded by either the Rust engine or the Python plugins —
`source` it into your shell before starting each process:
```bash
set -a && source .env && set +a
```

### 3. Start Python plugin server

Run from the `plugins/` directory, not `plugins/text/` — `text`'s
`pyproject.toml` puts `plugins/` on `sys.path` so the `text.*` package
imports resolve:
```bash
cd plugins
uv sync --project text
uv run --project text uvicorn text.main:app --host 0.0.0.0 --port 8001 --reload
```

**Optional: swap embedding model** for better multilingual support:
```bash
EMBED_MODEL=BAAI/bge-m3 uv run --project text uvicorn text.main:app --port 8001
```

**Optional: image plugin** (for `/query/image`, either caption or CLIP mode —
also run from `plugins/`):
```bash
uv sync --project image
IMAGE_EMBED_BACKEND=clip uv run --project image uvicorn image.main:app --host 0.0.0.0 --port 8002 --reload
```

### 4. Start Rust engine

```bash
cd core
DATA_DIR=../data cargo run --bin server
```

### 5. Ingest data

**From raw text** (entity extraction via LLM):
```bash
curl -X POST http://localhost:8000/ingest/text \
  -H 'Content-Type: application/json' \
  -d '{"text": "Alice is the CEO of Acme Corp and works with Bob, the CTO."}'
```

**From structured JSON:**
```bash
curl -X POST http://localhost:8000/ingest/json \
  -H 'Content-Type: application/json' \
  -d '{
    "entities": [
      {"id": "e1", "name": "Alice", "type": "Person", "props": {"role": "CEO"}},
      {"id": "e2", "name": "Acme Corp", "type": "Company", "props": {}}
    ],
    "relations": [
      {"from": "e1", "to": "e2", "type": "works_at", "weight": 1.0}
    ]
  }'
```

**From file using CLI:**
```bash
cd core
cargo run --bin ingest -- --input ../data/your_data.json --data-dir ../data
```

**Docker (full stack):**
```bash
cp .env.example .env   # set OPENAI_API_KEY
docker-compose up
# localhost:8000  ← Rust engine
# localhost:8001  ← Python plugin
```

### 6. Query

```bash
# Default (balanced mode)
curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "Who works at Acme Corp?"}'

# Semantic search
curl ... -d '{"query": "...", "mode": "semantic"}'

# Relationship traversal
curl ... -d '{"query": "...", "mode": "relationship"}'

# Entity lookup (hub nodes ranked higher)
curl ... -d '{"query": "...", "mode": "entity"}'

# Control response verbosity
curl ... -d '{"query": "...", "response": "minimal"}'   # answer + total_ms only
curl ... -d '{"query": "...", "response": "standard"}'  # + nodes + key stats (default)
curl ... -d '{"query": "...", "response": "full"}'      # + edges + all timing stats

# Full custom options
curl ... -d '{
  "query": "...",
  "mode": "semantic",
  "response": "full",
  "options": {
    "hnsw_k": 30,
    "bfs_depth": 3,
    "bfs_max_nodes": 1000,
    "context_top_n": 80,
    "context_min_score": 0.2,
    "bidirectional": true,
    "weights": {"alpha": 0.6, "beta": 0.3, "gamma": 0.1}
  }
}'
```

---

## API Reference

### Ingest

| Method | Path           | Description                                        |
|--------|----------------|----------------------------------------------------|
| POST   | `/ingest/text` | Extract entities from raw text, add to graph       |
| POST   | `/ingest/json` | Add pre-structured entities + relations to graph   |

**`POST /ingest/text`** request:
```json
{
  "text": "Alice is the CEO of Acme Corp.",
  "resolution": {
    "mode": "embedding",
    "threshold": 0.92,
    "match_type": false
  }
}
```

**`POST /ingest/json`** request:
```json
{
  "entities": [{"id": "e1", "name": "Alice", "type": "Person", "props": {}}],
  "relations": [{"from": "e1", "to": "e2", "type": "works_at", "weight": 1.0}],
  "resolution": {"mode": "embedding"}
}
```

**Ingest response:**
```json
{
  "ingested": 3,
  "new_nodes": 2,
  "resolved": 1,
  "delta_size": 47,
  "merge_triggered": false
}
```

`resolved` counts entities that were matched to an existing node via embedding similarity (entity resolution). `merge_triggered` indicates whether a background graph rebuild was started.

### Query

Full reference (request/response schema for every endpoint below) is in
[`docs/API_REFERENCE.md`](docs/API_REFERENCE.md). Quick overview:

| Method | Path              | Description                                                        |
|--------|-------------------|---------------------------------------------------------------------|
| POST   | `/query`          | Legacy — selects text or vector mode based on fields present       |
| POST   | `/query/text`     | Text query: embed → HNSW → BFS → score → LLM                       |
| POST   | `/query/vector`   | Pre-computed embedding — skips the embed step                      |
| POST   | `/query/node`     | BFS from a known node ID — no HNSW, no LLM, subgraph only           |
| POST   | `/query/image`    | Image query (URL or base64) — embed via caption or CLIP, see below |
| POST   | `/query/multihop` | Iterative reasoning — LLM requests graph expansion for up to `max_hops` iterations |

**`POST /query`** request:
```json
{
  "query": "Who leads engineering at Acme Corp?",
  "mode": "balanced",
  "response": "standard",
  "options": {
    "hnsw_k": 20,
    "bfs_depth": 2,
    "bfs_max_nodes": 500,
    "context_top_n": 50,
    "context_min_score": 0.3,
    "bidirectional": false,
    "weights": {"alpha": 0.5, "beta": 0.3, "gamma": 0.2}
  }
}
```

All fields except `query` are optional. `mode` sets scoring weights; `options` provides fine-grained control and overrides both `mode` and server defaults.

**Response profiles:**

| `response`   | Fields returned                                        |
|--------------|--------------------------------------------------------|
| `"minimal"`  | `answer`, `stats.total_ms`, `stats.cache_hit`          |
| `"standard"` | + `subgraph.nodes`, `stats.seed_nodes`, `embed_ms`, `llm_ms` |
| `"full"`     | + `subgraph.edges`, all timing stats                   |

**`standard` response example:**
```json
{
  "answer": "Bob is the CTO of Acme Corp and leads the engineering team.",
  "subgraph": {
    "nodes": [
      {
        "id": 1,
        "name": "Bob",
        "type": "Person",
        "props": {"role": "CTO"},
        "score": 0.847,
        "vector_sim": 0.91,
        "hop": 0,
        "is_seed": true
      }
    ]
  },
  "stats": {
    "total_ms": 821,
    "cache_hit": false,
    "seed_nodes": 5,
    "subgraph_nodes": 23,
    "context_nodes": 12,
    "embed_ms": 38,
    "llm_ms": 743
  }
}
```

**`full` response** also includes:
```json
{
  "subgraph": {
    "nodes": [...],
    "edges": [
      {"from": "Bob", "to": "Acme Corp", "weight": 1.0, "edge_type": "works_at"}
    ]
  },
  "stats": {
    "total_ms": 821, "cache_hit": false,
    "seed_nodes": 5, "subgraph_nodes": 23, "context_nodes": 12,
    "embed_ms": 38, "search_ms": 1, "bfs_ms": 0, "score_ms": 2, "llm_ms": 743
  }
}
```

**`POST /query/image`** — same response format as `/query/text`, but the input is an image:
```json
{
  "image_url": "https://example.com/photo.jpg",
  "question": "What is shown in this image?"
}
```
The image plugin embeds it via either backend, set with `IMAGE_EMBED_BACKEND`:
- `caption` (default) — Vision LLM captions the image, then the caption is text-embedded (shares the text plugin's vector space)
- `clip` — CLIP image encoder embeds the pixels directly, no LLM call, true visual similarity. Requires `EMBED_MODEL=clip-ViT-B-32` on *both* plugins for cross-modal text+image search — see `.env.example`

### Management

| Method | Path                    | Auth | Description                               |
|--------|-------------------------|------|--------------------------------------------|
| GET    | `/health`               | —    | Liveness check + summary metrics          |
| GET    | `/metrics`              | —    | Prometheus text format                    |
| GET    | `/graph/stats`          | —    | Current graph + delta node/edge counts    |
| GET    | `/nodes`                | —    | Search nodes by name/type                 |
| GET    | `/nodes/{id}`           | —    | Fetch single node by numeric ID           |
| GET    | `/edges`                | —    | Search edges                              |
| GET/POST | `/export/graph`       | key  | Export the graph as JSON or NDJSON        |
| POST   | `/import/graph`         | key  | Import entities/relations from JSON       |
| POST   | `/import/graph/upload`  | key  | Import from an uploaded file (multipart)  |
| POST   | `/delta/merge`          | key  | Force an immediate graph rebuild          |

**`GET /graph/stats`:**
```json
{
  "nodes": 1240,
  "edges": 4832,
  "delta_nodes": 7,
  "delta_edges": 12,
  "delta_pending_merge": false
}
```

**`GET /nodes?q=alice&type=Person&limit=20`:**
```json
{
  "nodes": [{"id": 5, "name": "Alice", "type": "Person", "props": {}, "weight": 0.83}],
  "count": 1
}
```
Parameters: `q` (name substring, case-insensitive), `type` (exact entity type), `limit` (max 500, default 50).

---

## Entity Resolution

When new data is ingested, the engine checks each new entity against the existing graph using embedding cosine similarity. If a match exceeds the threshold, the new entity is merged into the existing node instead of creating a duplicate.

```
New entity "Acme Corporation" (embedding: [...])
    ↓
HNSW search: nearest existing nodes
    ↓
cosine_sim("Acme Corp") = 0.97 > threshold 0.92 → MERGE
cosine_sim("Bob Smith") = 0.12 < threshold      → skip
    ↓
resolved_count += 1, no new node created
```

Resolution is also applied within a single ingest batch (intra-batch dedup).

**Configure per-request:**
```json
{
  "text": "...",
  "resolution": {
    "mode": "embedding",
    "threshold": 0.85,
    "match_type": true
  }
}
```

| Field       | Default      | Description                                          |
|-------------|--------------|------------------------------------------------------|
| `mode`      | `"embedding"` | `"embedding"` or `"none"` (disable)                |
| `threshold` | `0.92`       | Cosine similarity cutoff. Lower = more aggressive merging. |
| `match_type`| `false`      | If `true`, entities must share the same type to merge. |

---

## Scoring Formula

```
score(node) = α·vector_sim + β·graph_proximity + γ·node_weight

graph_proximity = edge_weight / (hop + 1)     (1.0 for seed nodes)
node_weight     = (in_degree + out_degree) / max_combined
```

| Mode             | α    | β    | γ    | Use case                              |
|------------------|------|------|------|---------------------------------------|
| `balanced`       | 0.50 | 0.30 | 0.20 | General RAG (default)                 |
| `semantic`       | 0.70 | 0.20 | 0.10 | Meaning-based / similarity search     |
| `relationship`   | 0.30 | 0.60 | 0.10 | Graph traversal, find connections     |
| `entity`         | 0.40 | 0.20 | 0.40 | Important hub nodes, named entity lookup |

---

## Performance (typical, single node)

| Metric              | Value                          |
|---------------------|--------------------------------|
| Vector search       | ~1–2 ms (HNSW, 1M vectors)     |
| BFS traversal       | ~0.5 ms (CSR, depth=2)         |
| Scoring 500 nodes   | ~2 ms                          |
| Embed query         | ~30–50 ms (Python)             |
| LLM generate        | ~500–1500 ms                   |
| **Total p50**       | **~600 ms**                    |
| **Cache hit**       | **< 5 ms**                     |
| RAM (1M nodes)      | ~800 MB (graph + HNSW + cache) |

---

## Environment Variables

Full list with defaults is in `.env.example`. Key variables:

**Server:**

| Variable             | Default                         | Description                      |
|----------------------|---------------------------------|----------------------------------|
| `BIND_ADDR`          | `0.0.0.0:8000`                  | Listen address                   |
| `RUST_LOG`           | `info`                          | Log level                        |
| `DATA_DIR`           | `<next to binary>/data`         | Path to binary data files        |
| `PLUGIN_CONFIG_FILE` | `<next to binary>/plugins.toml` | Plugin endpoint config file      |

**Query pipeline (server defaults, overridable per-request):**

| Variable             | Default | Description                                |
|----------------------|---------|--------------------------------------------|
| `HNSW_K`             | `20`    | Seed nodes from vector search              |
| `BFS_DEPTH`          | `2`     | BFS expansion depth                        |
| `BFS_MAX_NODES`      | `500`   | Max nodes collected during BFS             |
| `CONTEXT_TOP_N`      | `50`    | Top-N nodes sent to LLM                    |
| `CONTEXT_MIN_SCORE`  | `0.3`   | Minimum relevance score for LLM context    |

**Entity resolution:**

| Variable                  | Default      | Description                           |
|---------------------------|--------------|---------------------------------------|
| `RESOLUTION_MODE`         | `embedding`  | `embedding` or `none`                 |
| `RESOLUTION_THRESHOLD`    | `0.92`       | Cosine similarity cutoff              |
| `RESOLUTION_MATCH_TYPE`   | `false`      | Require same type to merge            |

**Cache & delta:**

| Variable               | Default | Description                               |
|------------------------|---------|-------------------------------------------|
| `EMBED_CACHE_SIZE`     | `50000` | Max cached embedding vectors              |
| `QUERY_CACHE_SIZE`     | `10000` | Max cached query results                  |
| `QUERY_CACHE_TTL_SECS` | `300`   | Query cache TTL in seconds                |
| `DELTA_MERGE_THRESHOLD`| `500`   | Trigger graph rebuild after N writes      |

**Plugin — endpoints:**

| Variable                      | Default                 | Description                                   |
|-------------------------------|--------------------------|------------------------------------------------|
| `PLUGIN_URL`                  | `http://localhost:8001` | Fallback plugin URL (all ops, when unset in `plugins.toml`) |
| `PLUGIN_CONNECT_TIMEOUT_SECS` | `5`                      | TCP connect timeout                           |
| `PLUGIN_EMBED_TIMEOUT_SECS`   | `30`                     | HTTP timeout for `/embed*` calls              |
| `PLUGIN_EXTRACT_TIMEOUT_SECS` | `60`                     | HTTP timeout for `/extract`                   |
| `PLUGIN_GENERATE_TIMEOUT_SECS`| `120`                    | HTTP timeout for `/generate`                  |

**Plugin — AI models (set on the plugin server, see `.env.example`):**

| Variable              | Default            | Description                                          |
|-----------------------|--------------------|-------------------------------------------------------|
| `OPENAI_API_KEY`      | —                  | Required for `/extract` and `/generate`               |
| `OPENAI_BASE_URL`     | `https://api.openai.com/v1` | OpenAI-compatible endpoint — also works with Gemini compat, Groq, Ollama, LM Studio, vLLM |
| `EMBED_MODEL`         | `all-MiniLM-L6-v2` | SentenceTransformers model — also read by the image plugin in CLIP mode, see below |
| `EXTRACT_MODEL`       | `gpt-4o-mini`      | Model for entity extraction                            |
| `GENERATE_MODEL`      | `gpt-4o-mini`      | Model for answer generation                            |
| `IMAGE_EMBED_BACKEND` | `caption`          | Image plugin mode: `caption` (Vision LLM → text embed) or `clip` (CLIP image encoder). In `clip` mode, `EMBED_MODEL` must be `clip-ViT-B-32` on *both* plugins so text and image queries share a vector space |

**Auth:**

| Variable                       | Default                   | Description                                  |
|---------------------------------|---------------------------|-----------------------------------------------|
| `MASTER_KEY`                    | _(empty = auth disabled)_ | Single API key checked on every request       |
| `RATE_LIMIT_PER_MINUTE`         | `60`                      | Requests per minute per key                   |
| `RATE_LIMIT_BURST`              | `20`                      | Burst allowance per key                       |
| `RATE_LIMIT_PUBLIC_PER_MINUTE`  | `120`                     | Requests per minute per IP, unauthenticated routes |
| `CORS_ALLOWED_ORIGINS`          | _(empty = allow all)_     | Comma-separated allowed origins               |

---

## Plugin System

Plugins are any HTTP server that implements the interface in `docs/PLUGIN_INTERFACE.md`. Any language works — Python, Go, Node.js, etc.

Each plugin operation (embed / extract / generate) can point to a different server:

```toml
# plugins.toml
[embed]
url = "http://embed-server:8001"

[generate]
url        = "http://llm-server:8002"
auth_token = "my-secret"          # Bearer token for HTTP endpoints

# Unix socket alternative (same machine, lower latency, auth skipped):
# [embed]
# socket = "/tmp/plugin-embed.sock"
```

---

## Roadmap

| Phase | Status | Goal                                              |
|-------|--------|---------------------------------------------------|
| 1     | ✅     | Python pipeline + brute vector search             |
| 2     | ✅     | CSR graph + HNSW + mmap vector store              |
| 3     | ✅     | Delta store + WAL + hot-swap graph                |
| 4     | ✅     | Query cache + metrics + auth + rate limiter       |
| 5     | ✅     | Plugin interface spec + multi-language support    |
| 6     | ✅     | Entity resolution (embedding cosine similarity)   |
| 7     | ✅     | DTO validation + ResponseProfile + unified errors |
| 8     | ✅     | `edge_type` end-to-end + node search API          |
| 9     | ✅     | Unix socket transport for plugins (hyper direct)  |
| 10    | ✅     | Multi-hop reasoning (`/query/multihop`, `/reason`)|
| 11    | ✅     | Distributed ingest (fs2 WAL locking, instance IDs)|
| 12    | ✅     | `external_id` stable node ID + edge_id + distributed merge fix |
| 13    | ✅     | Image nodes — image plugin, `/query/image`, cross-modal search (v0.3.0) |
| 14    | ✅     | CLIP image embedding backend (`IMAGE_EMBED_BACKEND=clip`) — see [CHANGELOG.md](CHANGELOG.md) |
