# Test Case: `POST /query` (legacy)

Backward-compat endpoint — selects text or vector mode based on which fields
are present in the body (`vector` present → vector mode, else → text mode).

## TC-6.1 — Text mode (no `vector` field)

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Who works at Acme Corp?", "mode": "relationship"}'
```

**Response — `200 OK`** — identical shape/behavior to `POST /query/text` (see [01-query-text.md](01-query-text.md) TC-1.4 for the same query/mode combo):
```json
{
  "answer": "**Alice** and **Bob** both work at Acme Corp. Alice is the CEO (since 2018) and Bob is the CTO (since 2019).",
  "subgraph": {"nodes":[
    {"id":4,"name":"Acme Corp","score":0.8849715,"vector_sim":0.8721905,"hop":0,"is_seed":true},
    {"id":2,"name":"Alice","score":0.87348413,"vector_sim":0.8594267,"hop":0,"is_seed":true},
    {"id":3,"name":"Bob","score":0.84104025,"vector_sim":0.82337797,"hop":0,"is_seed":true},
    {"id":0,"name":"Ant photo","score":0.18440387,"vector_sim":0.20489317,"hop":0,"is_seed":true},
    {"id":1,"name":"Cat photo","score":0.18207002,"vector_sim":0.20230001,"hop":0,"is_seed":true}
  ]},
  "stats": {"total_ms":5487,"cache_hit":false,"seed_nodes":5,"subgraph_nodes":5,"context_nodes":5,"embed_ms":57,"llm_ms":5429}
}
```

**Assertion**: this endpoint exists purely for backward compatibility — new integrations should use `/query/text` directly since it's semantically identical but explicit about the mode. Do not build new features against `/query` expecting it to gain new capabilities; per [`docs/plan/roadmap.md`](../docs/plan/roadmap.md) it's frozen at parity with `/query/text`/`/query/vector`.

## TC-6.2 — Empty body (real behavior: `200 OK`, not a validation error!)

```bash
curl -s -w "\n%{http_code}" -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" -d '{}'
```

**Response — `200 OK`** — this genuinely surprised us; unlike `/query/text` (TC-1.2 in [01-query-text.md](01-query-text.md), which requires `query` and rejects with `422` when missing), the legacy `/query`'s `QueryReq.query` field is truly optional at the DTO level with no post-deserialization check that at least one of `query`/`vector` was supplied:
```json
{
  "answer": "It looks like your question didn't come through — the \"Question:\" field appears to be empty. Could you please share what you'd like to know? I'm ready to answer based on the knowledge graph, which includes information about **Alice** (CEO), **Bob** (CTO), **Acme Corp**, and their relationships.",
  "subgraph": {"nodes": ["... 6 nodes returned, ranked by whatever an empty-string embedding happens to be closest to ..."]},
  "stats": {"total_ms":6013,"cache_hit":false,"seed_nodes":6,"subgraph_nodes":6,"context_nodes":6,"embed_ms":71,"llm_ms":5942}
}
```

**Real gotcha**: an empty `query` string still gets embedded (costing a real plugin call, `embed_ms: 71` here) and still runs the full HNSW→BFS→score→LLM pipeline — it isn't short-circuited as an invalid/no-op request. The LLM ends up correctly noticing the question is empty and asking the user to clarify, but the engine did a full (wasted) retrieval pass first. If your integration might accidentally send an empty query, add client-side validation — the engine won't catch it for you on this endpoint.
