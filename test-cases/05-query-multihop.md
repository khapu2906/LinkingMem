# Test Case: `POST /query/multihop`

Iterative reasoning: embed → HNSW → BFS → score (same as `/query/text`) →
`/reason` on the plugin → if `done=false`, expand and repeat, up to `max_hops`.

## TC-5.1 — Happy path: question the graph can't fully answer

```bash
curl -s -X POST http://localhost:8000/query/multihop \
  -H "Content-Type: application/json" \
  -d '{"query": "What technologies does the team at Acme Corp use?", "max_hops": 2}'
```

**Response — `200 OK`**
```json
{
  "answer": "The available information doesn't include details about the specific technologies, tools, or tech stack used by the team at Acme Corp. All that's known is that Acme Corp is a technology company based in Silicon Valley (founded in 2010), with Alice serving as CEO and Bob as CTO leading the engineering team — but no information about their technology stack or tooling is recorded. You may want to consult a more detailed source or reach out directly to someone at the company for that information.",
  "subgraph": {"nodes": [
    {"id":3,"name":"Bob","score":0.89594764,"vector_sim":0.0,"hop":0,"is_seed":false},
    {"id":2,"name":"Alice","score":0.87783307,"vector_sim":0.0,"hop":0,"is_seed":false},
    {"id":4,"name":"Acme Corp","score":0.8655513,"vector_sim":0.0,"hop":0,"is_seed":false},
    {"id":0,"name":"Ant photo","score":0.16687074,"vector_sim":0.0,"hop":0,"is_seed":false},
    {"id":1,"name":"Cat photo","score":0.15892415,"vector_sim":0.0,"hop":0,"is_seed":false}
  ]},
  "stats": {"total_ms":13644,"cache_hit":false,"seed_nodes":0,"subgraph_nodes":5,"context_nodes":5,"embed_ms":188,"llm_ms":13456}
}
```

**Real behavior worth noting**:
- `is_seed: false` for **every** node, and `vector_sim: 0.0` across the board, and `seed_nodes: 0` — unlike every other query endpoint. The multihop response's node list reflects the *final accumulated context* across all reasoning iterations, not a single HNSW seed pass, so the seed/vector_sim fields (which describe the *first* retrieval step) don't carry the same meaning here. Don't assume `/query/multihop`'s node metadata matches `/query/text`'s semantics 1:1 despite the identical JSON shape.
- The LLM correctly recognized the graph has no data to answer this specific question and said so, rather than hallucinating — a good sign for the `/generate` prompt's grounding instructions, not something the engine itself controls.
- `llm_ms: 13456` out of `total_ms: 13644` — almost all latency is the LLM reasoning step(s), not engine overhead.

## TC-5.2 — `max_hops` out of range

```bash
curl -s -w "\n%{http_code}" -X POST http://localhost:8000/query/multihop \
  -H "Content-Type: application/json" -d '{"query": "test", "max_hops": 0}'
```

**Response — `400 Bad Request`**
```
max_hops: max_hops must be 1–5
```

Same for `max_hops: 6` or higher — valid range is strictly 1–5 (`core/src/api/dto/query.rs::validate_max_hops`).

## TC-5.3 — `max_hops` omitted (default)

```bash
curl -s -X POST http://localhost:8000/query/multihop \
  -H "Content-Type: application/json" -d '{"query": "Who is the CEO?"}'
```

**Expected**: defaults to `max_hops: 2` (`default_max_hops()` in `core/src/api/dto/query.rs`) — not configurable via env var despite `MULTIHOP_DEFAULT_MAX_HOPS` appearing in some older docs/config drafts; that var is dead and was removed. Override per-request via `max_hops` if you need a different default.
