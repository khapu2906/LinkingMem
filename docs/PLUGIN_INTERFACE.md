# Plugin Interface Specification

This document defines the contract between the **AI Graph Engine core** (Rust) and any **plugin** (any language). A plugin is any HTTP server that implements the endpoints below.

The core communicates with plugins over:
- **HTTP** — for remote plugins or cross-machine deployments
- **Unix socket** — for local plugins on the same machine (lower latency, zero auth overhead)

The wire format is always **JSON over HTTP/1.1**.

---

## Transport

### HTTP
```
Base URL:  http://<host>:<port>
```

### Unix Socket
```
Socket:    /tmp/plugin-<name>.sock
Requests:  same HTTP format, host header is ignored
```

Configure in `plugins.toml`:
```toml
[plugins.embed_text]
socket = "/tmp/LinkingMem-embed.sock"   # unix socket — auth is skipped entirely

[plugins.generate]
url        = "http://localhost:8001"
auth_token = "my-secret"               # HTTP — Bearer token required

[plugins.embed_image]
url = "http://localhost:8002"          # image plugin

[plugins.image_store]
url = "http://localhost:8002"          # image plugin
```

The plugin must listen on at least one transport. Unix socket auth is skipped (transport-level security); HTTP auth uses `Authorization: Bearer <auth_token>` when `auth_token` is set in `plugins.toml` (engine side). On the plugin server side (reference implementation), set the matching `PLUGIN_AUTH_TOKEN` env var to require and check that Bearer token — leave unset to accept unauthenticated requests.

---

## Endpoints

### `GET /health`

Liveness check. The core calls this:
- At startup to confirm the plugin is ready
- Before every request that needs the plugin (embed/extract/generate), using a **5-second TTL cache**

**Request**: no body.

**Response `200 OK`**:
```json
{ "status": "ok" }
```

**Response `503 Service Unavailable`** (plugin not ready):
```json
{ "status": "loading", "reason": "model not yet loaded" }
```

If the health check fails (non-200 or `"status" != "ok"`), the core returns `503 plugin_unavailable` to the caller immediately — it does not attempt embed/extract/generate.

The TTL cache means at most one health probe per 5 seconds, so there is no per-request overhead in the steady state.

---

### `POST /embed/text`

Convert texts into dense vector embeddings.

**Request**:
```json
{
  "texts": ["Alice works at Acme Corp.", "Bob leads the engineering team."]
}
```

| Field   | Type             | Required | Description                  |
|---------|------------------|----------|------------------------------|
| `texts` | `array[string]`  | yes      | Batch of texts to embed. Min 1, max 512 items. |

**Response `200 OK`**:
```json
{
  "vectors": [
    [0.021, -0.143, 0.887, "..."],
    [0.034,  0.201, 0.756, "..."]
  ],
  "dim":   384,
  "model": "all-MiniLM-L6-v2"
}
```

| Field     | Type                    | Description                                           |
|-----------|-------------------------|-------------------------------------------------------|
| `vectors` | `array[array[float32]]` | One vector per input text, same order as `texts`.     |
| `dim`     | `integer`               | Dimension of each vector. Must be consistent across all calls. |
| `model`   | `string`                | Model name used for this request (informational, ignored by core). |

**Constraints**:
- `vectors[i]` must correspond to `texts[i]`.
- All vectors must have the same dimension.
- Vectors should be **unit-normalised** (L2 norm ≈ 1.0). The core uses cosine similarity.
- `dim` must not change between calls for the same plugin instance.

The core calls `/embed/text` for **both** node texts and edge texts concurrently (two parallel requests per ingest). The batch size for each call is bounded by the number of entities or relations in the request.

**Error `400 Bad Request`**:
```json
{ "error": "texts array is empty" }
```

Config (reference implementation):
- `EMBED_MODEL` — sentence-transformers model name (default `all-MiniLM-L6-v2`).
- `EMBED_BACKEND` — `"torch"` (default) or `"onnx"`.
- `EMBED_BATCH_SIZE` — sentences per inference batch (default `32`).
- `EMBED_MAX_CONCURRENCY` — max simultaneous encode calls (default `4`).
- `EMBED_WARMUP` — set to `"0"` to skip model warmup on startup (default: enabled).

---

### `POST /embed/image`

> **This section describes the image plugin's implementation**
> (`plugins/image/embed.py`, port 8002), which supports both backends below.
> The text plugin *also* exposes a `POST /embed/image` route
> (`plugins/text/embed_image.py`, port 8001) — that one is **hardcoded to
> the caption pipeline only** and does not read `IMAGE_EMBED_BACKEND` at
> all. Setting `IMAGE_EMBED_BACKEND=clip` on the text plugin has no effect;
> CLIP mode requires running the separate image plugin.

Generate an embedding for an image by URL or base64 data-URI. The image
plugin supports two backends, selected via `IMAGE_EMBED_BACKEND` on that
process (default `caption`):

**`caption` backend** — load image bytes → Vision LLM generates a dense caption
→ caption is embedded with the same sentence-transformers model as
`/embed/text` (`EMBED_MODEL`, 384-dim by default) → vector returned in the
shared embedding space. This allows image nodes and text nodes to be searched
together in one HNSW index — no separate image index required, but query
quality depends on caption fidelity and costs one LLM call per image.

**`clip` backend** — load image bytes → CLIP image encoder embeds the pixels
directly (`EMBED_MODEL=clip-ViT-B-32`, 512-dim) → unit-normalised vector
returned. No LLM call, true visual similarity. To search this index by text,
the text plugin's `/embed/text` must *also* run with `EMBED_MODEL=clip-ViT-B-32`
(CLIP's text tower) — otherwise text queries embed at the wrong dimension and
either error out or silently return near-zero similarity against every node.
CLIP cross-modal (text↔image) cosine similarity runs structurally lower than
text-to-text similarity — lower `CONTEXT_MIN_SCORE` (e.g. 0.15) accordingly.

**Request**:
```json
{ "image_url": "https://example.com/photo.jpg" }
```

Or with a base64 data-URI:
```json
{ "image_url": "data:image/jpeg;base64,/9j/4AAQSkZJRgAB..." }
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image_url` | `string` | yes | `http(s)://` URL or `data:<mime>;base64,<payload>` URI. Max 20 MB after decoding. |

**Response `200 OK`** (caption backend):
```json
{
  "vector":  [0.021, -0.143, 0.887, "..."],
  "dim":     384,
  "caption": "A modern open-plan office with standing desks and large windows.",
  "model":   "gpt-4o-mini"
}
```

**Response `200 OK`** (clip backend) — `caption` is always empty, no LLM ran:
```json
{
  "vector":  [0.021, -0.143, 0.887, "..."],
  "dim":     512,
  "caption": "",
  "model":   "clip-ViT-B-32"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `vector` | `array[float32]` | Unit-normalised embedding. Same dimension as `/embed/text`. |
| `dim` | `integer` | Embedding dimension. Must match `/embed/text` for cross-modal search. |
| `caption` | `string` | Caption generated by the Vision LLM in caption mode; empty string in clip mode. |
| `model` | `string` | Model used for the embedding (informational). |

**Constraints**: same unit-normalisation and consistent `dim` requirements as `/embed/text`.

Config:
- `IMAGE_EMBED_BACKEND` — `"caption"` (default) or `"clip"`.
- `IMAGE_CAPTION_MODEL` env var selects the vision LLM (caption backend only) — any model name accepted by your OpenAI-compatible provider. Falls back to `GENERATE_MODEL`, then `gpt-4o-mini`.
- `EMBED_MODEL` selects the embedding model — sentence-transformers model for caption-embedding in caption mode (should match the text plugin), or `clip-ViT-B-32` in clip mode.

---

### `POST /store`

Persist an image to local disk and return a stable HTTP URL.

Images are content-addressed: `SHA-256(raw_bytes)` → `data/images/<hash>.<ext>`. Uploading the same image twice returns the same URL.

The core calls this endpoint when `[image] auto_store = true` in `plugins.toml`, before calling `/embed/image`. This replaces ephemeral base64 blobs or external URLs with a permanent local URL that is stored on the graph node.

**Request** (provide exactly one of `url` or `data`):
```json
{ "url": "https://example.com/photo.jpg" }
```
```json
{ "data": "data:image/jpeg;base64,/9j/4AAQSkZJRgAB..." }
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `url` | `string` | one of | External `http(s)://` URL. Plugin downloads the image. |
| `data` | `string` | one of | Base64 data-URI (`data:<mime>;base64,<payload>`). |

**Response `200 OK`**:
```json
{
  "url":          "http://localhost:8002/images/a3f8d1...c4.jpg",
  "filename":     "a3f8d1...c4.jpg",
  "size_bytes":   148432,
  "content_type": "image/jpeg"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `url` | `string` | Stable served URL. The core stores this as `image_url` on the graph node. |
| `filename` | `string` | `<sha256>.<ext>` — content-addressed filename. |
| `size_bytes` | `integer` | Raw image size in bytes. |
| `content_type` | `string` | Detected MIME type. |

**Error `413`** when image exceeds 50 MB. **Error `422`** when the URL cannot be downloaded or the data-URI is malformed.

Config:
- `IMAGE_LOCAL_DIR` — storage directory (default: `./data/images`)
- `IMAGE_SERVE_BASE_URL` — base URL prefix for returned URLs (default: `http://localhost:8002`)

---

### `GET /images/{filename}`

Serve a stored image file. No auth required.

`filename` must be a bare filename (no path separators or `..`). Returns the file with correct `Content-Type`.

**Error `404`** if the file does not exist. **Error `400`** if `filename` contains path traversal characters.

---

### `POST /extract`

Extract entities and relations from a text passage.

**Request**:
```json
{
  "text": "Alice is the CEO of Acme Corp and works with Bob, the CTO."
}
```

| Field  | Type     | Required | Description           |
|--------|----------|----------|-----------------------|
| `text` | `string` | yes      | Raw text to analyse.  |
| `hints` | `object` | no      | Per-request LLM customization — see [LlmHints](#llmhints). |

**Response `200 OK`** — the reference implementation (`plugins/text/extract.py`) only produces `full_context`; it relies on the engine's `embed_context → full_context → name` fallback rather than generating `embed_context` itself. Other implementations may choose to populate `embed_context` directly for better embedding quality:
```json
{
  "entities": [
    {
      "id": "e1",
      "name": "Alice",
      "type": "Person",
      "props": { "role": "CEO" },
      "full_context":  "Alice là CEO của Acme Corp, phụ trách chiến lược và vận hành toàn công ty"
    },
    {
      "id": "e2",
      "name": "Bob",
      "type": "Person",
      "props": { "role": "CTO" },
      "full_context":  "Bob là CTO của Acme Corp, phụ trách kỹ thuật và sản phẩm"
    },
    {
      "id": "e3",
      "name": "Acme Corp",
      "type": "Company",
      "props": {},
      "full_context":  "Acme Corp là công ty công nghệ có trụ sở tại Silicon Valley"
    }
  ],
  "relations": [
    {
      "from": "e1", "to": "e3",
      "type": "works_at", "weight": 1.0,
      "full_context":  "Alice làm việc tại Acme Corp với vai trò CEO"
    },
    {
      "from": "e2", "to": "e3",
      "type": "works_at", "weight": 1.0,
      "full_context":  "Bob làm việc tại Acme Corp với vai trò CTO"
    },
    {
      "from": "e1", "to": "e2",
      "type": "collaborates_with", "weight": 0.7,
      "full_context":  "Alice và Bob cộng tác chặt chẽ trong việc điều hành Acme Corp"
    }
  ]
}
```

**Entity object**:

| Field          | Type     | Required | Description                                                                        |
|----------------|----------|----------|------------------------------------------------------------------------------------|
| `id`           | `string` | yes      | Unique within this response. Used as key in `relations`.                           |
| `name`         | `string` | yes      | Display name.                                                                      |
| `type`         | `string` | yes      | Entity type label e.g. `Person`, `Company`, `Product`.                            |
| `props`        | `object` | yes      | Arbitrary key-value metadata. Use `{}` if none.                                    |
| `full_context`  | `string` | yes      | Verbose description for LLM answer generation. Can be long.                        |
| `embed_context` | `string` | no       | Short dense text (1–2 sentences) for NodeHnswIndex embedding. Falls back to `full_context` then `name` if absent. Recommended to include. |

**Relation object**:

| Field           | Type     | Required | Description                                                                              |
|-----------------|----------|----------|------------------------------------------------------------------------------------------|
| `from`          | `string` | yes      | `id` of the source entity.                                                               |
| `to`            | `string` | yes      | `id` of the target entity.                                                               |
| `type`          | `string` | yes      | Relation label e.g. `works_at`, `leads`, `uses`.                                        |
| `weight`        | `float`  | yes      | Confidence score in `[0.0, 1.0]`.                                                        |
| `full_context`  | `string` | yes      | Verbose description of the relation for LLM context.                                    |
| `embed_context` | `string` | no       | Short dense text for EdgeHnswIndex embedding. Falls back to `full_context` then `type` if absent. Recommended to include. |

**Constraints**:
- `from` and `to` must reference `id` values present in `entities`.
- `weight` must be in `[0.0, 1.0]`.
- Empty `entities` and `relations` arrays are valid (no entities found).
- `full_context` must be non-empty. If the LLM cannot produce one, fall back to `name` (entity) or `type` (relation).
- `embed_context` should be 1–2 sentences capturing the key identity/role. Keep it under ~200 characters for best embedding quality.

---

### `POST /generate`

Generate a natural-language answer given retrieved context nodes and a query.

**Request**:
```json
{
  "query": "Who leads the engineering team at Acme Corp?",
  "context": [
    {
      "id":           2,
      "name":         "Bob",
      "node_type":    "Person",
      "props":        { "role": "CTO" },
      "full_context": "Bob là CTO của Acme Corp, phụ trách kỹ thuật và sản phẩm",
      "score":        0.92
    },
    {
      "id":           3,
      "name":         "Acme Corp",
      "node_type":    "Company",
      "props":        {},
      "full_context": "Acme Corp là công ty công nghệ tại Silicon Valley",
      "score":        0.81
    }
  ],
  "relations": [
    { "from_node": "Bob", "to_node": "Acme Corp", "weight": 1.0, "edge_type": "works_at" }
  ]
}
```

| Field       | Type            | Required | Description                                                     |
|-------------|-----------------|----------|-----------------------------------------------------------------|
| `query`     | `string`        | yes      | The original user question.                                     |
| `context`   | `array[object]` | yes      | Top-ranked nodes from the graph, sorted by `score` desc.        |
| `relations` | `array[object]` | no       | Edges between context nodes. Empty array if no edges exist.     |
| `hints`     | `object`        | no       | Per-request LLM customization — see [LlmHints](#llmhints).     |

**Context node object**:

| Field          | Type      | Required | Description                                       |
|----------------|-----------|----------|---------------------------------------------------|
| `id`           | `integer` | yes      | Internal node ID assigned by the core.            |
| `name`         | `string`  | yes      | Entity name.                                      |
| `node_type`    | `string`  | yes      | Entity type label e.g. `Person`, `Company`.       |
| `props`        | `object`  | yes      | Entity properties. Use `{}` if none.              |
| `full_context` | `string`  | yes      | Rich semantic description. Use in LLM prompt.     |
| `score`        | `float`   | yes      | Relevance score computed by the core.             |

**Relation object**:

| Field       | Type     | Required | Description                                                              |
|-------------|----------|----------|--------------------------------------------------------------------------|
| `from_node` | `string` | yes      | Name of the source node.                                                 |
| `to_node`   | `string` | yes      | Name of the target node.                                                 |
| `weight`    | `float`  | yes      | Edge weight in `[0.0, 1.0]`.                                             |
| `edge_type` | `string` | no       | Relation label (e.g. `works_at`, `leads`). Omitted if empty or unknown.  |

**Response `200 OK`**:
```json
{
  "answer": "Bob is the CTO of Acme Corp and leads the engineering team."
}
```

| Field    | Type     | Description             |
|----------|----------|-------------------------|
| `answer` | `string` | Non-empty answer string. |

Config (reference implementation, shared with `/extract` and `/reason`):
- `OPENAI_API_KEY` / `OPENAI_BASE_URL` — OpenAI-compatible LLM credentials (works with OpenAI, Ollama, Gemini compat, Groq, etc).
- `GENERATE_MODEL` / `EXTRACT_MODEL` — model name per purpose (default `gpt-4o-mini` for both).
- `LLM_MAX_CONCURRENCY` — max concurrent LLM calls across `/extract`, `/generate`, and `/reason` combined (default `8`). Each call may block a thread; keep this ≤ your provider's rate limit.

---

### `POST /reason`

Multi-hop reasoning step. The core calls this iteratively when using `/query/multihop`.

**Request**:
```json
{
  "query":          "What technologies does the AI team at Acme Corp use?",
  "context":        [ /* same shape as /generate context */ ],
  "relations":      [ /* same shape as /generate relations */ ],
  "iteration":      0,
  "max_iterations": 2,
  "hints":          { "rules": ["Only request follow_ups if absolutely necessary"] }
}
```

| Field            | Type            | Required | Description                                            |
|------------------|-----------------|----------|--------------------------------------------------------|
| `query`          | `string`        | yes      | Original user question.                                |
| `context`        | `array[object]` | yes      | Current accumulated context nodes.                     |
| `relations`      | `array[object]` | no       | Edges between context nodes.                           |
| `iteration`      | `integer`       | no (default `0`) | Current hop index (0-based).                       |
| `max_iterations` | `integer`       | no (default `2`) | Total hops allowed. Use to decide when to force answer. |
| `hints`          | `object`        | no       | Per-request LLM customization — see [LlmHints](#llmhints). |

**Response `200 OK`** — Form 1 (final answer):
```json
{ "answer": "The AI team uses PyTorch and CUDA.", "follow_ups": [], "done": true }
```

**Response `200 OK`** — Form 2 (needs more context):
```json
{ "answer": "Missing info about tech stack.", "follow_ups": ["PyTorch", "TensorFlow"], "done": false }
```

| Field        | Type            | Description                                                                    |
|--------------|-----------------|--------------------------------------------------------------------------------|
| `answer`     | `string`        | Final answer (when `done=true`) or brief explanation of what's missing.        |
| `follow_ups` | `array[string]` | Entity names the core should look up next. Max 5. Empty when `done=true`.      |
| `done`       | `boolean`       | `true` = stop iterating and use `answer`. `false` = expand and call again.     |

**Rules the plugin must follow**:
- When `iteration >= max_iterations - 1`, always set `done=true`.
- `follow_ups` must be exact entity names (as they appear or would appear in the graph).
- Only request follow_ups when the missing information would materially change the answer.

---

## LlmHints

Optional object sent in `/extract`, `/generate`, and `/reason` requests. Plugins should apply these to customise the LLM call for that request.

```json
{
  "system_prompt":   "You are a concise assistant. Answer in one sentence.",
  "rules":           ["Answer in Vietnamese", "Never mention entity IDs"],
  "extend_context":  ["The company was founded in 2015", "HQ is in Hanoi"]
}
```

| Field            | Type            | Applied by       | Effect                                                                     |
|------------------|-----------------|------------------|----------------------------------------------------------------------------|
| `system_prompt`  | `string \| null` | extract / generate / reason | Replaces the operation's default system prompt entirely.  |
| `rules`          | `array[string]` | extract / generate / reason | Appended as extra rules after the default rules block.    |
| `extend_context` | `array[string]` | generate / reason           | Injected as additional context snippets before the question. |

All fields are optional with safe defaults (null / [] / []). Plugins must handle a missing `hints` field gracefully.

---

## Error Handling

All error responses use standard HTTP status codes with a JSON body:

```json
{ "error": "<human-readable message>" }
```

| Status | Meaning                                              |
|--------|------------------------------------------------------|
| `400`  | Invalid request (missing fields, wrong types, etc.)  |
| `500`  | Internal plugin error (model crash, OOM, etc.)       |
| `503`  | Plugin not ready (still loading model)               |

The core treats any non-`2xx` response as a failed call and surfaces it as `502 bad_gateway` to the API caller. A `503` from the health endpoint specifically triggers `503 plugin_unavailable` instead.

---

## Plugin Descriptor (optional but recommended)

### `GET /info`

Returns metadata about the plugin. Not required for operation but useful for debugging and the plugin registry.

**Response `200 OK`**:
```json
{
  "name":         "minilm-embed",
  "version":      "1.2.0",
  "capabilities": ["embed/text"],
  "dim":          384,
  "language":     "python",
  "model":        "all-MiniLM-L6-v2"
}
```

| Field          | Type            | Description                                         |
|----------------|-----------------|-----------------------------------------------------|
| `name`         | `string`        | Unique plugin identifier.                           |
| `version`      | `string`        | SemVer string.                                      |
| `capabilities` | `array[string]` | Subset of `["embed/text", "embed/image", "store", "extract", "generate", "reason"]`. |
| `dim`          | `integer`       | Embedding dimension. Present when `embed/text` or `embed/image` in capabilities. |
| `language`     | `string`        | Implementation language (informational).            |
| `model`        | `string`        | Underlying model name (informational).              |

---

## Versioning

There is currently **no version negotiation mechanism** — the core does not
send an API version header, and plugins are not expected to check for one.
Compatibility is tracked informally via this document: breaking changes to
an endpoint's request/response shape should be called out in
[CHANGELOG.md](CHANGELOG.md) and, where practical, kept backward
compatible (new fields optional with sane defaults) rather than breaking.

---

## Reference Implementation (Python)

Two plugin packages ship with the engine:

| Package | Path | Port | Capabilities |
|---------|------|------|-------------|
| `LinkingMem-text-plugin` | `plugins/text/` | 8001 | `embed/text`, `embed/image`, `extract`, `generate`, `reason` |
| `LinkingMem-image-plugin` | `plugins/image/` | 8002 | `store`, `embed/image` |

Both packages must be run with `plugins/` (not `plugins/text/` or
`plugins/image/`) as the working directory — each `pyproject.toml` sets
`pythonpath = [".."]` so the `text.*`/`image.*` package imports resolve.

Start the text plugin (handles embed + extract + generate):
```bash
cd plugins
OPENAI_API_KEY=your-key uv run --project text uvicorn text.main:app --host 0.0.0.0 --port 8001
```

Start the image plugin (handles image storage + embed — caption or CLIP mode):
```bash
cd plugins
IMAGE_EMBED_BACKEND=clip uv run --project image uvicorn image.main:app --host 0.0.0.0 --port 8002
```

The image plugin is optional — the text plugin also exposes `POST /embed/image`, hardcoded to the caption backend, and can handle image embedding on its own if you don't need local storage or CLIP mode. Use the separate image plugin when you want `[image] auto_store = true` or `IMAGE_EMBED_BACKEND=clip`.

---

## Plugin Deployment Modes

Configure which server handles each operation in `plugins.toml`. Endpoints are fully independent — mix and match as needed.

### Mode 1 — Text plugin only (no image support)

All text operations in one process. Image nodes are not supported.

```bash
cd plugins
OPENAI_API_KEY=your-key uv run --project text uvicorn text.main:app --host 0.0.0.0 --port 8001
```

`plugins.toml`:
```toml
[plugins.embed_text]
transport = "unix"
socket    = "/tmp/ai-graph-plugin.sock"

[plugins.extract]
transport = "unix"
socket    = "/tmp/ai-graph-plugin.sock"

[plugins.generate]
transport = "unix"
socket    = "/tmp/ai-graph-plugin.sock"
```

### Mode 2 — Text plugin + image plugin (full feature set)

Text plugin handles text embed/extract/generate; image plugin handles image storage and vision embed.

```bash
# Terminal 1: text plugin (cwd must be plugins/, not plugins/text/)
cd plugins && OPENAI_API_KEY=your-key uv run --project text uvicorn text.main:app --port 8001

# Terminal 2: image plugin (cwd must be plugins/, not plugins/image/)
cd plugins && uv run --project image uvicorn image.main:app --port 8002
```

`plugins.toml`:
```toml
[plugins.embed_text]
transport = "unix"
socket    = "/tmp/ai-graph-plugin.sock"

[plugins.embed_image]
transport = "http"
url       = "http://localhost:8002"

[plugins.image_store]
transport = "http"
url       = "http://localhost:8002"

[plugins.extract]
transport = "unix"
socket    = "/tmp/ai-graph-plugin.sock"

[plugins.generate]
transport = "unix"
socket    = "/tmp/ai-graph-plugin.sock"

[image]
auto_store = true   # store images to disk before embedding
```

### Mode 3 — Custom embed model, keep reference for LLM

Replace the embedding model with a custom multilingual one, keep Gemini for extraction and generation.

```bash
# Terminal 1: custom embed server (only needs /health + /embed/text)
cd plugins && uv run uvicorn my_embed_server:app --port 8003

# Terminal 2: text plugin for extract + generate (cwd must be plugins/)
cd plugins && OPENAI_API_KEY=your-key uv run --project text uvicorn text.main:app --port 8001
```

`plugins.toml`:
```toml
[plugins.embed_text]
transport = "http"
url       = "http://localhost:8003"   # custom model

[plugins.extract]
transport = "http"
url       = "http://localhost:8001"   # text plugin

[plugins.generate]
transport = "http"
url       = "http://localhost:8001"   # text plugin
```

### Mode 4 — External plugin over HTTP

Run your plugin on a different machine or in a different language. The engine only cares that the HTTP contract is followed.

```toml
[plugins.embed_text]
transport  = "http"
url        = "http://embed-service.internal:9000"
auth_token = "shared-secret"

[plugins.extract]
transport  = "http"
url        = "http://llm-service.internal:9001"
auth_token = "shared-secret"

[plugins.generate]
transport  = "http"
url        = "http://llm-service.internal:9001"
auth_token = "shared-secret"
```

**Plugin timeout**: configure `PLUGIN_EMBED_TIMEOUT_SECS`, `PLUGIN_EXTRACT_TIMEOUT_SECS`, `PLUGIN_GENERATE_TIMEOUT_SECS` (defaults: 30s / 60s / 120s) for slow external plugins.

---

## Minimal Plugin Checklist

### Text plugin (embed + extract + generate)

- [ ] `GET /health` returns `{ "status": "ok" }` when ready (within 60 seconds of startup)
- [ ] `POST /embed/text` returns vectors with consistent `dim` across all calls
- [ ] All vectors are unit-normalised (L2 norm ≈ 1.0)
- [ ] `POST /extract` returns `entities` and `relations` arrays (can be empty)
- [ ] Each entity has a non-empty `full_context` string
- [ ] Each entity has an `embed_context` string (recommended: 1–2 sentences, identity + role)
- [ ] Each relation has a non-empty `full_context` string
- [ ] Each relation has an `embed_context` string (recommended: 1–2 sentences describing the relationship)
- [ ] `POST /generate` receives `full_context` per context node and uses it in the LLM prompt
- [ ] `POST /generate` returns non-empty `answer` string
- [ ] Non-`2xx` responses include `{ "error": "..." }` body

### Image plugin (store + embed/image) — only needed for image nodes

- [ ] `GET /health` returns `{ "status": "ok" }` when ready
- [ ] `POST /store` accepts `{ "url": "..." }` or `{ "data": "data:..." }` and returns `{ "url": "...", "filename": "...", "size_bytes": N, "content_type": "..." }`
- [ ] `GET /images/{filename}` serves the stored file with the correct `Content-Type`
- [ ] `POST /embed/image` accepts `{ "image_url": "..." }` and returns a unit-normalised vector with the **same `dim` as the text plugin's `/embed/text`** (cross-modal search requires a shared vector space — see `IMAGE_EMBED_BACKEND` above)
- [ ] Non-`2xx` responses include `{ "error": "..." }` body
