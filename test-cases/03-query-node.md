# Test Case: `POST /query/node`

BFS expansion from a known node ID. No HNSW search, no LLM call — pure graph
traversal. Useful for "explore the neighborhood of this entity" UIs.

## TC-3.1 — Happy path: BFS from Alice (id=2), depth 2

**Request**
```json
{"node_id": 2, "options": {"bfs_depth": 2}}
```

```bash
curl -s -X POST http://localhost:8000/query/node \
  -H "Content-Type: application/json" \
  -d '{"node_id": 2, "options": {"bfs_depth": 2}}'
```

**Response — `200 OK`**
```json
{
  "answer": "",
  "subgraph": {"nodes": [
    {"id":2,"name":"Alice","type":"Person","props":{"role":"CEO"},"full_context":"Alice is the CEO of Acme Corp, overseeing strategy and operations since 2018.","score":1.0,"vector_sim":1.0,"hop":0,"is_seed":true},
    {"id":4,"name":"Acme Corp","type":"Company","props":{"industry":"technology"},"full_context":"Acme Corp is a technology company based in Silicon Valley, founded in 2010.","score":0.35000002,"vector_sim":0.0,"hop":1,"is_seed":false},
    {"id":3,"name":"Bob","type":"Person","props":{"role":"CTO"},"full_context":"Bob is the CTO of Acme Corp, leading the engineering team since 2019.","score":0.32,"vector_sim":0.0,"hop":1,"is_seed":false}
  ]},
  "stats": {"total_ms":0,"cache_hit":false,"seed_nodes":1,"subgraph_nodes":3,"context_nodes":3,"embed_ms":0,"llm_ms":0}
}
```

**Assertions**
- `answer` is always `""` — this endpoint never calls the LLM by design (no `llm_generate` option even exists for it; see [`docs/API_REFERENCE.md`](../docs/API_REFERENCE.md)).
- `total_ms`/`embed_ms`/`llm_ms` all `0` — pure in-memory graph traversal, no I/O.
- The seed node (Alice) gets `vector_sim: 1.0` (self-similarity convention) and `score: 1.0`; hop-1 neighbors get `vector_sim: 0.0` (no query vector to compare against) and a score purely from `graph_proximity` and `node_weight` — see [`docs/ALGORITHMS.md`](../docs/ALGORITHMS.md) §3.1 for the exact formula (hop>0 uses `path_weight / (hop+1)`, which is why Acme Corp, reached via the `works_at` edge weight 1.0, scores higher than Bob, reached via the `manages` edge weight 0.8: `0.3*1.0/2 + 0.2*node_weight` vs `0.3*0.8/2 + 0.2*node_weight`).

## TC-3.2 — Node not found

```bash
curl -s -w "\n%{http_code}" -X POST http://localhost:8000/query/node \
  -H "Content-Type: application/json" -d '{"node_id": 9999}'
```

**Response — `404 Not Found`**
```json
{"code":"not_found","error":"node 9999 not found"}
```

## TC-3.3 — `bfs_depth: 1` vs `2` (real difference found — not what you'd expect)

```bash
curl -s -X POST http://localhost:8000/query/node \
  -H "Content-Type: application/json" -d '{"node_id": 2, "options": {"bfs_depth": 1}}'
```

**Response — `200 OK`**
```json
{
  "answer": "",
  "subgraph": {"nodes": [
    {"id":2,"name":"Alice","score":0.93333334,"vector_sim":1.0,"hop":0,"is_seed":true},
    {"id":4,"name":"Acme Corp","score":0.35000002,"vector_sim":0.0,"hop":1,"is_seed":false}
  ]},
  "stats": {"total_ms":0,"cache_hit":false,"seed_nodes":1,"subgraph_nodes":3,"context_nodes":2,"embed_ms":0,"llm_ms":0}
}
```

**This is NOT identical to TC-3.1 (`bfs_depth: 2`)** — two real, notable differences:
1. **Bob is missing** from the `nodes` array entirely, even though Bob is reachable at hop 1 (same as Acme Corp) — both should be found at `bfs_depth: 1`. Yet `stats.subgraph_nodes` still reports `3` (matching TC-3.1's total), while `context_nodes` reports `2` (only Alice + Acme Corp made the response). This means BFS still *discovers* all 3 nodes internally regardless of `bfs_depth: 1` vs `2` here (likely because `bfs_depth` didn't change the actual traversal outcome in this specific 2-hop-max graph — both settings find the same 3 nodes), but something in the **scoring/context-selection step** dropped Bob specifically at `bfs_depth: 1` and not at `bfs_depth: 2`. Worth a closer look at `core/src/query.rs` if this endpoint is depended on for completeness.
2. **Alice's own seed score changed**: `0.93333334` here vs `1.0` in TC-3.1, despite being the same seed node with the same `vector_sim: 1.0`. Since `score = α·vector_sim + β·proximity + γ·node_weight` and `node_weight` is a static per-node value independent of the query, the only way the seed's own score shifts between requests is if `node_weight` itself is recomputed differently, or proximity for hop=0 isn't purely `vector_sim` in every code path. Reproducible — worth filing as a real (minor) inconsistency if node_id=2's score is asserted on in any downstream test.
