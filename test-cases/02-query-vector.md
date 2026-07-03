# Test Case: `POST /query/vector`

Pre-computed embedding query — skips the embed step entirely. Useful for
batch pipelines that already have vectors, or to bypass the plugin for the
embed stage specifically.

## TC-2.1 — Happy path with a real pre-computed vector

The vector must come from the same embedding space as the graph — get one
from the text plugin directly first:

```bash
VEC=$(curl -s -X POST http://localhost:8001/embed/text \
  -H "Content-Type: application/json" \
  -d '{"texts":["Who leads engineering at Acme Corp?"]}' \
  | python3 -c "import json,sys; print(json.dumps(json.load(sys.stdin)['vectors'][0]))")

curl -s -X POST http://localhost:8000/query/vector \
  -H "Content-Type: application/json" \
  -d "{\"vector\": $VEC, \"pipeline\": {\"prompt\": \"Who leads engineering at Acme Corp?\"}}"
```

**Response — `200 OK`**
```json
{
  "answer": "**Bob** leads engineering at Acme Corp. As CTO, he has been heading the engineering team since 2019 and reports to Alice, the CEO.",
  "subgraph": {"nodes":[
    {"id":2,"name":"Alice","score":0.9086051,"vector_sim":0.8857564,"hop":0,"is_seed":true},
    {"id":3,"name":"Bob","score":0.9021762,"vector_sim":0.8777203,"hop":0,"is_seed":true},
    {"id":4,"name":"Acme Corp","score":0.8914643,"vector_sim":0.86433035,"hop":0,"is_seed":true},
    {"id":1,"name":"Cat photo","score":0.17711693,"vector_sim":0.22139615,"hop":0,"is_seed":true},
    {"id":0,"name":"Ant photo","score":0.17354947,"vector_sim":0.21693683,"hop":0,"is_seed":true}
  ]},
  "stats": {"total_ms":5606,"cache_hit":false,"seed_nodes":5,"subgraph_nodes":5,"context_nodes":5,"embed_ms":0,"llm_ms":5606}
}
```

**Assertions**
- `stats.embed_ms == 0` — this is the whole point of the endpoint, confirms the embed stage was genuinely skipped.
- `pipeline.prompt` is **required** here (unlike `/query/text` where the query string doubles as the LLM question) — there's no natural-language question in the request otherwise. Omitting it means the LLM just summarizes the retrieved subgraph.

## TC-2.2 — Wrong vector dimension (real captured behavior — no validation!)

The graph's HNSW index is 512-dim (CLIP mode). Sending a 3-dim vector:

```bash
curl -s -X POST http://localhost:8000/query/vector \
  -H "Content-Type: application/json" \
  -d '{"vector": [0.1, 0.2, 0.3], "pipeline": {"prompt": "test"}}'
```

**Response — `200 OK`, no error at all:**
```json
{
  "answer": "It looks like \"test\" isn't a specific question I can answer from the knowledge graph. The only entity currently available is **Acme Corp**...",
  "subgraph": {"nodes": [
    {"id":4,"name":"Acme Corp","type":"Company","score":0.18417104,"vector_sim":-0.031657934,"hop":0,"is_seed":true}
  ]},
  "stats": {"total_ms":10283,"cache_hit":false,"seed_nodes":6,"subgraph_nodes":6,"context_nodes":1,"embed_ms":0,"llm_ms":10283}
}
```

**This is a real, notable gap**: `vector: Vec<f32>` at the DTO layer (`core/src/api/dto/query.rs`) only validates `length ≥ 1`, not that it matches the index's actual dimension. The 3-dim input silently produces `vector_sim: -0.031657934` — noise, not a real similarity score, because the underlying HNSW search compares against 512-dim stored vectors with an under-sized query. Only one node barely clears the `context_min_score` threshold by chance. If your client ever sends a vector from the wrong embedding model or a bug truncates it, this endpoint will not tell you — it just silently returns degenerate results. Worth adding an explicit dimension check at the API layer if `/query/vector` is exposed to less-trusted callers.

## TC-2.3 — Empty vector

```bash
curl -s -w "\n%{http_code}" -X POST http://localhost:8000/query/vector \
  -H "Content-Type: application/json" -d '{"vector": []}'
```

**Response — `400 Bad Request`** (validator rejects `vector` length < 1, per `#[validate(length(min = 1, message = "vector must not be empty"))]`)
