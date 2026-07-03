# Test Case: `POST /query/image`

Image query — embed via caption or CLIP backend (`IMAGE_EMBED_BACKEND` on the
image plugin) → HNSW → BFS → score → LLM. This stack runs CLIP mode.

## TC-4.1 — Happy path: exact image match

**Request**
```json
{
  "image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg",
  "question": "What insect is this?"
}
```

```bash
curl -s -X POST http://localhost:8000/query/image \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg", "question": "What insect is this?"}'
```

**Response — `200 OK`**
```json
{
  "answer": "The insect shown is a **carpenter ant**, as identified by the \"Ant photo\" entity, which is described as \"A macro photo of a carpenter ant.\"",
  "subgraph": {"nodes": [
    {"id":0,"name":"Ant photo","type":"Image","score":0.8,"vector_sim":1.0,"hop":0,"is_seed":true,"image_url":"https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg"},
    {"id":1,"name":"Cat photo","type":"Image","score":0.4777838,"vector_sim":0.5972297,"hop":0,"is_seed":true,"image_url":"https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cat_November_2010-1a.jpg/960px-Cat_November_2010-1a.jpg"}
  ]},
  "stats": {"total_ms":12420,"cache_hit":false,"seed_nodes":2,"subgraph_nodes":2,"context_nodes":2,"embed_ms":0,"llm_ms":12420}
}
```

**Assertions**
- `vector_sim: 1.0` for the exact same image URL — confirms CLIP embedding is deterministic and correctly matches identical content.
- `score: 0.8` for the exact match = `0.5*1.0 + 0.3*max(vector_sim,0.0) + 0.2*node_weight` with `node_weight=0` for an isolated image node (balanced mode default weights) → `0.5 + 0.3 = 0.8` ✓.
- `image_url` field present on both nodes (image nodes only — absent for text-only nodes, confirmed in [01-query-text.md](01-query-text.md)).
- Response schema is otherwise identical to `/query/text` — same `subgraph`/`stats` shape.

## TC-4.2 — Omitting `question`/`pipeline.prompt` entirely

```bash
curl -s -X POST http://localhost:8000/query/image \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg"}'
```

**Response — `200 OK`** (captured after [12-import-graph.md](12-import-graph.md)'s test data was added, hence the extra "Dog photo" node reusing the same ant image URL — that's expected, not a bug):
```json
{
  "answer": "It looks like no question was included in your request. Please provide your question, and I'll answer it based on the knowledge graph context provided.",
  "subgraph": {"nodes": [
    {"id":5,"name":"Dog photo","score":0.8666666,"vector_sim":0.99999994},
    {"id":0,"name":"Ant photo","score":0.79999995,"vector_sim":0.99999994},
    {"id":1,"name":"Cat photo","score":0.47778383,"vector_sim":0.5972298}
  ]}
}
```

**Real behavior, not what you might assume**: without a question, the docstring in `core/src/api/dto/query.rs` says the LLM "summarises the context subgraph" — but the actual `code_combo`/OpenAI-compatible model in this stack instead explicitly asks the caller to provide a question, rather than describing what it found. This is a prompt/model behavior detail (see the system prompt in `plugins/text/generate.py`), not an engine bug, but worth knowing if your integration relies on getting a description when `question` is omitted.

## TC-4.3 — Broken image URL (plugin-level failure)

```bash
curl -s -w "\n%{http_code}" -X POST http://localhost:8000/query/image \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://upload.wikimedia.org/wikipedia/commons/2/2c/Golde33443.jpg", "question": "test"}'
```

**Response — `502 Bad Gateway`** (captured verbatim from a real 404 image URL during testing)
```json
{"code":"bad_gateway","error":"embed_image failed: HTTP status client error (500 Internal Server Error) for url (http://image:8002/embed/image)"}
```

**Note**: the image plugin itself returns `500` (its own image-fetch step got a `404` from the source URL — logged on the image plugin as `CLIP embed error: Client error '404 Not Found'`), and the engine correctly translates any non-2xx plugin response into a clean `502` rather than crashing or silently proceeding — see [12-import-graph.md](12-import-graph.md) for a related code path that used to fail silently instead of erroring cleanly.

## TC-4.4 — Cross-modal: image scored against text-only nodes

Querying with an image when the graph also has Person/Company text nodes —
confirms CLIP's cross-modal similarity (image ↔ text) works but scores much
lower than same-modality matches:

```bash
curl -s -X POST http://localhost:8000/query/image \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg", "question": "What insect is this?"}'
```
```json
{
  "subgraph": {"nodes": [
    {"name":"Ant photo","score":0.8,"vector_sim":1.0},
    {"name":"Cat photo","score":0.4777838,"vector_sim":0.5972297},
    {"name":"Alice","score":0.37253344,"vector_sim":0.21566677},
    {"name":"Acme Corp","score":0.36744297,"vector_sim":0.20930368},
    {"name":"Bob","score":0.3599447,"vector_sim":0.19993085}
  ]}
}
```

**Note**: text nodes (Alice/Bob/Acme Corp) show `vector_sim ≈ 0.2` against an ant photo — non-zero (CLIP genuinely computed *some* cross-modal similarity) but far below the `image↔image` match (1.0) or even the unrelated-but-same-modality Cat photo (0.6). This is expected CLIP behavior, not a bug — see [`docs/ALGORITHMS.md`](../docs/ALGORITHMS.md) §3.1 and the `CONTEXT_MIN_SCORE=0.15` tuning note in the main [README](README.md).
