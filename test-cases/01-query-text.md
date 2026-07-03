# Test Case: `POST /query/text`

Text query — embed → HNSW search → BFS expand → score → LLM generate.

## TC-1.1 — Happy path: question answerable from graph

**Request**
```
POST /query/text
Content-Type: application/json
```
```json
{
  "query": "Who is the CEO of Acme Corp?",
  "mode": "balanced"
}
```

**curl**
```bash
curl -s -X POST http://localhost:8000/query/text \
  -H "Content-Type: application/json" \
  -d '{"query": "Who is the CEO of Acme Corp?", "mode": "balanced"}'
```

**Response — `200 OK`** (captured verbatim, only trimmed for length)
```json
{
  "answer": "**Alice is the CEO of Acme Corp.** She has been overseeing the company's strategy and operations since 2018 and also manages Bob, who serves as CTO.",
  "subgraph": {
    "nodes": [
      {"id":2,"name":"Alice","type":"Person","props":{"role":"CEO"},"full_context":"Alice is the CEO of Acme Corp, overseeing strategy and operations since 2018.","score":0.9271775,"vector_sim":0.90897185,"hop":0,"is_seed":true},
      {"id":3,"name":"Bob","type":"Person","props":{"role":"CTO"},"full_context":"Bob is the CTO of Acme Corp, leading the engineering team since 2019.","score":0.91266346,"vector_sim":0.8908293,"hop":0,"is_seed":true},
      {"id":4,"name":"Acme Corp","type":"Company","props":{"industry":"technology"},"full_context":"Acme Corp is a technology company based in Silicon Valley, founded in 2010.","score":0.90422297,"vector_sim":0.8802787,"hop":0,"is_seed":true},
      {"id":1,"name":"Cat photo","type":"Image","props":{"subject":"cat"},"full_context":"A photo of a domestic cat","score":0.17600484,"vector_sim":0.22000605,"hop":0,"is_seed":true,"image_url":"https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cat_November_2010-1a.jpg/960px-Cat_November_2010-1a.jpg"},
      {"id":0,"name":"Ant photo","type":"Image","props":{"subject":"insect"},"full_context":"A macro photo of a carpenter ant","score":0.16909146,"vector_sim":0.21136433,"hop":0,"is_seed":true,"image_url":"https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg"}
    ]
  },
  "stats": {"total_ms":8219,"cache_hit":false,"seed_nodes":5,"subgraph_nodes":5,"context_nodes":5,"embed_ms":199,"llm_ms":8019}
}
```

**Assertions**
- `200 OK`
- `answer` mentions "Alice" and "CEO"
- `subgraph.nodes[0].name == "Alice"` (highest score for this query)
- `stats.embed_ms < 500` (CLIP text embed is fast, no LLM involved)
- All 5 graph nodes returned as `hnsw_k` default (20) exceeds total node count — every node is a "seed" here at `hop:0`. This is expected with a small graph, not a bug.

## TC-1.2 — Missing required field `query`

**Request**
```bash
curl -s -w "\n%{http_code}" -X POST http://localhost:8000/query/text \
  -H "Content-Type: application/json" -d '{}'
```

**Response — `422 Unprocessable Entity`**
```
Failed to deserialize the JSON body into the target type: missing field `query` at line 1 column 2
```

**Assertions**
- `422`
- Body is plain text (Axum's built-in JSON extractor rejection), not the usual `{error, code}` shape — see [`docs/API_REFERENCE.md`](../docs/API_REFERENCE.md) Error Responses for the full list of shapes.

## TC-1.3 — Invalid `mode`

**Request**
```bash
curl -s -w "\n%{http_code}" -X POST http://localhost:8000/query/text \
  -H "Content-Type: application/json" -d '{"query": "test", "mode": "invalid_mode"}'
```

**Response — `400 Bad Request`**
```
mode: unknown mode 'invalid_mode'; valid: semantic, relationship, entity, balanced
```

## TC-1.4 — `mode` variants (score weighting)

Same query, different `mode` — only the weighting (α·vector_sim + β·proximity + γ·node_weight) changes, not which nodes are found.

| mode | α | β | γ | Use when |
|------|---|---|---|----------|
| `balanced` (default) | 0.5 | 0.3 | 0.2 | General RAG |
| `semantic` | 0.7 | 0.2 | 0.1 | Pure similarity |
| `relationship` | 0.3 | 0.6 | 0.1 | Graph traversal matters more |
| `entity` | 0.4 | 0.2 | 0.4 | Favor high-degree hub nodes |

```bash
curl -s -X POST http://localhost:8000/query/text \
  -H "Content-Type: application/json" \
  -d '{"query": "Who works at Acme Corp?", "mode": "relationship"}'
```
```json
{
  "answer": "**Alice** and **Bob** both work at Acme Corp. Alice is the CEO (since 2018) and Bob is the CTO (since 2019).",
  "subgraph": {"nodes":[
    {"id":4,"name":"Acme Corp","score":0.8849715,"vector_sim":0.8721905,"hop":0,"is_seed":true},
    {"id":2,"name":"Alice","score":0.87348413,"vector_sim":0.8594267,"hop":0,"is_seed":true},
    {"id":3,"name":"Bob","score":0.84104025,"vector_sim":0.82337797,"hop":0,"is_seed":true}
  ]},
  "stats": {"total_ms":5487,"cache_hit":false,"seed_nodes":5,"subgraph_nodes":5,"context_nodes":5,"embed_ms":57,"llm_ms":5429}
}
```

## TC-1.5 — `pipeline.llm_generate: false` (subgraph only, no LLM call)

```bash
curl -s -X POST http://localhost:8000/query/text \
  -H "Content-Type: application/json" \
  -d '{"query": "Acme Corp", "pipeline": {"llm_generate": false}}'
```

**Expected**: `answer` is an empty string, `stats.llm_ms` is `0`, `total_ms` is dramatically lower (no network round-trip to the LLM provider). Use this to test the retrieval pipeline in isolation from LLM latency/cost.

## TC-1.6 — `options` override (raise `context_min_score` to prune weak matches)

```bash
curl -s -X POST http://localhost:8000/query/text \
  -H "Content-Type: application/json" \
  -d '{"query": "Who is the CEO?", "options": {"context_min_score": 0.5}}'
```

**Expected**: only nodes scoring ≥ 0.5 appear in `subgraph.nodes` — in the seeded dataset, this drops the two low-relevance image nodes (score ~0.17) that otherwise appear on every text query in this small graph (see TC-1.1), leaving only Alice/Bob/Acme Corp.
