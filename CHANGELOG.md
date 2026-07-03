# Changelog

## Unreleased

### Bug fix: `/ingest/text` produced colliding `external_id`s across separate ingest calls

`external_id` was set directly from the LLM extraction response's per-entity
`id` field (e.g. `"e1"`, `"e2"`) whenever it was non-empty. That ID is scoped
to a *single* `/ingest/text` response — used internally only to resolve
`relations[].from`/`to` within the same extraction — and always restarts
from `"e1"` on every call. Two separate ingests therefore routinely produced
colliding `external_id`s (e.g. an unrelated "Frank" ingested in one call and
"Alice" ingested in another both ending up with `external_id: "e1"`),
silently breaking `external_id`'s documented guarantee of being a stable,
globally-unique identifier and making `CsrGraph::get_by_external_id()`
unreliable for anything ingested via `/ingest/text` after more than one call.

Fixed: `/ingest/text` now always derives `external_id` as `"{node_type}:{name}"`
(the same fallback `/ingest/json` already used when the caller omits an
`id`), ignoring the LLM's local extraction ID for this purpose entirely.
The LLM's local ID is still used as before to resolve relations within the
same response — that usage was already correct and is unaffected.

### Bug fix: `/import/graph` and `/import/graph/upload` never embedded imported nodes/edges (critical)

`apply_import()` in `core/src/api/handlers/export.rs` inserted every imported
node and edge into the delta buffer with an **empty vector**
(`s.delta.add_node(info, vec![])`) instead of calling the embed plugin,
regardless of whether the node had `image_url` set. This was undetected at
import time (`200 OK`, `nodes_added` reported correctly) but crashed the
*next* `POST /delta/merge` with:

```
thread 'tokio-rt-worker' panicked at src/vector/store.rs:75:13:
assertion `left == right` failed: dimension mismatch in vector store write
  left: 0
 right: 512
```

Worse, the panic fired mid-write — `nodes.json` was already saved with the
new node count, but `vectors.bin` was only partially written, leaving the
data directory permanently inconsistent (`vectors.bin size mismatch`
errors on every subsequent merge attempt until the data directory was
manually reset).

Fixed by giving `apply_import()` the same embed-then-add flow as
`/ingest/json`: text nodes are embedded via `/embed/text` (batched), image
nodes (any node with `image_url` set) via `/embed/image` (one call each),
and edges via `/embed/text` on their `embed_context`/`full_context`/
`edge_type`. A plugin failure (e.g. a broken `image_url`) now correctly
returns `502 bad_gateway` from the import call itself, before anything
touches the delta buffer — never a delayed crash on merge.

### New feature: CLIP image embedding backend

`plugins/image/embed.py` gained a second backend alongside the original
Vision LLM caption pipeline, selected via `IMAGE_EMBED_BACKEND`:
- `caption` (default, unchanged) — Vision LLM captions the image, then the
  caption is text-embedded.
- `clip` — a CLIP image encoder (`clip-ViT-B-32`, 512-dim) embeds the image
  directly. No LLM call, true visual similarity. For cross-modal text+image
  search in this mode, the text plugin's `EMBED_MODEL` must also be set to
  `clip-ViT-B-32` so both plugins share the same vector space — `EMBED_MODEL`
  is intentionally read by both plugins for this reason.
- CLIP cross-modal (text↔image) cosine similarity runs structurally lower
  than text-to-text similarity — `CONTEXT_MIN_SCORE` should be lowered
  (e.g. to ~0.15) when running in `clip` mode, or valid matches get silently
  dropped below the default 0.3 threshold.

### New field: `question` on `POST /query/image`

Convenience alias for `pipeline.prompt` — lets callers ask a question about
the retrieved image subgraph without nesting it under `pipeline`. If both
are set, `pipeline.prompt` wins.

### Config / docs cleanup
- Removed dead `API_KEYS` env var and the unused `ApiKeys` struct in
  `core/src/middleware/auth.rs` — auth was always gated by `MASTER_KEY`
  only; `API_KEYS` was never wired into the live middleware. Docs and
  `.env.example` now consistently reference `MASTER_KEY`.
- `.env.example` gained previously-undocumented vars that were already read
  by the engine or plugins: `HNSW_M`, `HNSW_EF_CONSTRUCTION`,
  `CORS_ALLOWED_ORIGINS`, `RATE_LIMIT_PUBLIC_PER_MINUTE`,
  `IMAGE_CAPTION_MODEL`, `IMAGE_LOCAL_DIR`, `IMAGE_SERVE_BASE_URL`,
  `EMBED_BACKEND`, `IMAGE_AUTO_STORE`.
- Removed dead `MULTIHOP_DEFAULT_MAX_HOPS` env var (not read anywhere;
  `/query/multihop`'s default is fixed in code at 2, override per-request
  via the `max_hops` field).
- Fixed `RATE_LIMIT_BURST` default inconsistency (was documented as `10` in
  some places, `20` in others) — the code default is `20`.

---

## v0.3.0 (2026-06-21)

### New feature: Image nodes (first-class graph citizens)

Image nodes live in the same HNSW vector space as text nodes — no separate index needed.

**Architecture: Vision LLM caption → text embed**
- Image URL (or base64 data-URI) sent to plugin `/embed/image`
- Plugin calls a configurable Vision LLM (`IMAGE_CAPTION_MODEL` env var — any model name accepted by the OpenAI-compatible endpoint set via `OPENAI_BASE_URL`; falls back to `GENERATE_MODEL`, then `gpt-4o-mini`) to generate a dense text caption
- Caption embedded via the same sentence-transformers model → same 384-dim vector space as text nodes
- Cross-modal similarity search works without any HNSW / VectorStore changes

### New feature: Image plugin (`plugins/image/`)

Separate Python process (default port 8002) with two responsibilities:

**Local image storage** (`POST /store` + `GET /images/{filename}`)
- Accepts a base64 data-URI (`data` field) or external URL (`url` field)
- Saves images content-addressed by `SHA-256(raw_bytes)` → `data/images/<hash>.<ext>`
- Returns stable URL: `http://localhost:8002/images/<hash>.<ext>`
- 50 MB hard limit; MIME-to-extension mapping for JPEG, PNG, GIF, WebP, BMP, TIFF, SVG
- Path-traversal protection on `GET /images/{filename}`

**Image embedding** (`POST /embed/image`)
- Same Vision LLM caption pipeline as the text plugin's `/embed/image`
- Own lazy-loaded sentence-transformers instance (independent from text plugin process)
- Must use the same `EMBED_MODEL` as the text plugin for cross-modal search to work correctly

### New feature: auto-store (`[image] auto_store`)

When `auto_store = true`, `/ingest/json` transparently persists every image node before embedding:
1. Call `POST /store` on the image plugin → get stable content-addressed URL
2. Replace `image_url` on the node with the stable URL (stored in `nodes.json`)
3. Call `POST /embed/image` with the stable URL

Falls back to the original URL/data-URI if the store call fails (warning logged, ingest continues).
Default: `auto_store = false`.

### New fields
- `NodeInfo.image_url: Option<String>` — URL or base64 data-URI. When set, `/ingest/json` routes the node through `/embed/image` instead of `/embed/text`. Persisted in `nodes.json` (backward-compatible: old snapshots without this field load cleanly, value defaults to `None`).
- `ExportNode.image_url: Option<String>` — persisted in export/import JSON and NDJSON. Omitted from output when `null` (`skip_serializing_if`).

### New APIs (engine)
- `POST /query/image` — query the graph from an image (URL or base64 data-URI). Plugin captions the image and runs the standard HNSW → BFS → score → LLM pipeline. Response format identical to `/query/text`.
- `PluginClient::embed_image(url: &str) -> Result<Vec<f32>>` — calls `/embed/image` on the configured embed_image endpoint.
- `PluginClient::store_image(data: &str) -> Result<String>` — calls `POST /store` on the image_store endpoint; returns the stable URL. Routes `data:` prefixes to the `data` field, `http(s)://` to the `url` field.

### New config
- `[plugins.embed_image]` in `plugins.toml` — image embed endpoint. Default: `http://localhost:8002`.
- `[plugins.image_store]` in `plugins.toml` — image store endpoint. Default: `http://localhost:8002`.
- `[image] auto_store = false` — set to `true` to persist images at ingest time.
- `PLUGIN_EMBED_IMAGE_URL` env var — override for embed_image endpoint.
- `PLUGIN_IMAGE_STORE_URL` env var — override for image_store endpoint.
- `IMAGE_AUTO_STORE` env var — runtime override for auto_store (`true`/`false`).
- `IMAGE_CAPTION_MODEL` env var in Python plugins — vision-capable model name accepted by the OpenAI-compatible endpoint (`OPENAI_BASE_URL`). Falls back to `GENERATE_MODEL`, then `gpt-4o-mini`.
- `IMAGE_LOCAL_DIR` env var in image plugin — storage directory (default: `./data/images`).
- `IMAGE_SERVE_BASE_URL` env var in image plugin — base URL for returned image URLs (default: `http://localhost:8002`).

### New plugin files (Python)
- `plugins/text/embed_image.py` — `POST /embed/image` on the text plugin. Uses the text plugin's existing embedding model; sufficient for deployments that don't need local storage.
- `plugins/image/` — new `LinkingMem-image-plugin` v0.1.0 package:
  - `store.py` — content-addressed local storage + static file serving
  - `embed.py` — vision LLM caption + sentence-transformers embed (own model instance)
  - `main.py` — FastAPI app, lifespan warmup, `/store`, `/images/{file}`, `/embed/image`, `/health`, `/info`
  - `schemas.py`, `auth.py`, `pyproject.toml`

### Tests
- `core/tests/test_image_nodes.rs` — 16 tests: NodeInfo serde roundtrip (with/without `image_url`), backward compat (old JSON without field → `None`), builder JSON parsing, base64 data-URI preservation, `ingest_json` text/image split logic, CSR build + BFS with image nodes, delta WAL roundtrip, merge preservation, save/load roundtrip, ExportNode serde (with + omit-null).

---

## v0.2.0 (2026-06-21)

### Breaking changes (internal format)
- `nodes.json` now includes `external_id` field on each node. Old snapshots load cleanly (`external_id` defaults to `""`) but nodes without `external_id` are not indexed in `external_id_index`.
- `edge_ids.json` added as a parallel file alongside `edge_types.json`. Ignored by older engine versions.

### Bug fixes
- **Distributed ingest data corruption (critical)** — In `merge_into()`, delta edges kept their original alloc'd IDs (e.g. `16_777_216` for INSTANCE_ID=1) as `from`/`to` after node IDs were reassigned to sequential CSR indices. This caused `CsrGraph::build()` to index out-of-bounds, silently corrupting the graph after every merge on non-zero instances. Fixed by building a `delta_id → new_csr_index` remap and applying it to all delta edges before CSR construction.

### New fields
- `NodeInfo.external_id: String` — stable public identifier set at ingest time. User-provided string ID from the payload, or auto-generated as `"{node_type}:{name}"`. Never reassigned at merge. Persisted in `nodes.json`.
- `EdgeInfo.edge_id: u64` — monotonic edge ID allocated by `DeltaStore.alloc_edge_id()` at ingest time. Unique within a process lifetime. Persisted in `edge_ids.json` (0 for edges from pre-v0.2.0 snapshots or base graph edges after merge).

### New APIs (engine-internal)
- `CsrGraph::get_by_external_id(id: &str) -> Option<u32>` — O(1) lookup from stable external ID to current CSR index.
- `DeltaStore::alloc_edge_id() -> u64` — monotonic edge ID allocator.

---

## v0.1.0

Initial release — see README for full feature list.
