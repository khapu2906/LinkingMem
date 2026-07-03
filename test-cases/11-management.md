# Test Case: Management endpoints

`GET /health`, `GET /metrics`, `GET /graph/stats`, `GET /nodes`, `GET /nodes/{id}`, `GET /edges` — all public, no auth required even when `MASTER_KEY` is set (per `docs/API_REFERENCE.md`).

## TC-11.1 — `GET /health`

```bash
curl -s http://localhost:8000/health
```

**Response — `200 OK`**
```json
{
  "status": "ok",
  "uptime_secs": 30,
  "plugin": {"reachable": true},
  "metrics": {
    "graph": {"nodes": 2, "edges": 0, "delta_size": 0},
    "ingest": {"total": 0, "failed": 0, "nodes_ingested": 0, "latency_p95_ms": 0},
    "queries": {"total": 0, "failed": 0, "latency_p50_ms": 0, "latency_p95_ms": 0, "latency_p99_ms": 0},
    "cache": {"hits": 0, "misses": 0, "hit_rate": "0.0%"}
  }
}
```

**Assertion**: `plugin.reachable: false` would indicate the text plugin's `/health` isn't responding — worth testing by stopping the `plugins` container (`docker compose stop plugins`) and re-checking; queries needing the plugin should then fail with `503 plugin_unavailable` (see [`docs/API_REFERENCE.md`](../docs/API_REFERENCE.md) Error Responses) while `/query/node` (pure graph, no plugin needed) should keep working.

## TC-11.2 — `GET /metrics` (Prometheus format)

```bash
curl -s http://localhost:8000/metrics | head -20
```

**Response — `200 OK`**, `Content-Type: text/plain`
```
# HELP queries_total Total query requests
# TYPE queries_total counter
queries_total 8
# HELP queries_failed_total Failed queries
# TYPE queries_failed_total counter
queries_failed_total 0
# HELP query_latency_ms Query end-to-end latency
# TYPE query_latency_ms histogram
query_latency_ms_bucket{le="50"} 1
query_latency_ms_bucket{le="100"} 1
query_latency_ms_bucket{le="250"} 1
query_latency_ms_bucket{le="500"} 1
query_latency_ms_bucket{le="1000"} 1
query_latency_ms_bucket{le="2500"} 1
query_latency_ms_bucket{le="+Inf"} 8
query_latency_ms_sum 65337
query_latency_ms_count 8
```

**Assertion**: standard Prometheus text exposition format — scrape-able directly by a Prometheus server. `queries_total` should monotonically increase across the whole test suite; a good CI check is asserting it increased by exactly the number of query-endpoint calls your test suite made.

## TC-11.3 — `GET /graph/stats`

```bash
curl -s http://localhost:8000/graph/stats
```

**Response — `200 OK`**
```json
{"nodes": 9, "edges": 4, "delta_nodes": 0, "delta_edges": 0, "delta_pending_merge": false}
```

## TC-11.4 — `GET /nodes` search with filters

```bash
curl -s "http://localhost:8000/nodes?q=a&type=Person&limit=10"
curl -s "http://localhost:8000/nodes?q=a&type=person&limit=10"   # lowercase
```

Both return the same 2 matches (`count: 2` — Alice and Frank, both `node_type: "Person"`, both names containing "a"):
```json
{"count":2,"nodes":[
  {"id":2,"name":"Alice","node_type":"Person","props":{"role":"CEO"}},
  {"id":6,"name":"Frank","node_type":"Person","props":{}}
]}
```

**Assertions**
- `type` filter is **case-insensitive** despite the source code's own doc-comment claiming "exact type" — confirmed: `type=Person` and `type=person` return identical results. Don't rely on case sensitivity here.
- `q` substring-matches `name` only, case-insensitive.

## ✅ Bug found and fixed: `external_id` collisions across separate `/ingest/text` calls

**Originally found** by inspecting the full node list after two separate
`/ingest/text` calls in this test session:
```
id  name       type     external_id
2   Alice      Person   e1
6   Frank      Person   e1          ← collided with Alice's external_id!
7   Acme Corp  Company  e2          ← collided with Bob's external_id!
```

**Root cause**: `/ingest/text`'s entity extraction assigns LLM-local IDs
(`e1`, `e2`, `e3`, ...) scoped to a *single request* — used only to resolve
`relations[].from`/`to` within that same extraction response. The handler
used this local ID directly as `external_id` whenever non-empty, with no
uniqueness check against the rest of the graph. Since every separate
`/ingest/text` call restarts this numbering from `e1`, two unrelated
ingests routinely produced colliding `external_id`s — directly
contradicting `external_id`'s documented purpose as *the* stable,
globally-unique identifier for cross-referencing.

**Fix** (`core/src/api/handlers/ingest.rs`): `external_id` is now always
`"{node_type}:{name}"` for `/ingest/text` — the same fallback format
`/ingest/json` already used when the caller omits an `id`. The LLM's local
ID is still used (correctly) to resolve relations within the same
extraction response; it's just never persisted as `external_id` anymore.

**Regression test** — same steps that found the bug, now clean:
```bash
curl -X POST http://localhost:8000/ingest/text -d '{"text": "Alice is the CEO of Acme Corp."}'
curl -X POST http://localhost:8000/ingest/text -d '{"text": "Frank works at Acme Corp."}'
curl -X POST http://localhost:8000/delta/merge
curl "http://localhost:8000/nodes?limit=20"
```
```
id  name       type     external_id
0   Alice      Person   Person:Alice
1   Frank      Person   Person:Frank
2   Acme Corp  Company  Company:Acme Corp
```
No collisions — confirmed by checking `len(external_ids) == len(set(external_ids))` across the node list.

**This wasn't caught by unit tests** (`core/tests/test_image_nodes.rs` tests
`external_id` uniqueness within a single ingest batch, not across multiple
`/ingest/text` calls) — the regression test above is a good candidate to
port into `core/tests/` as a permanent integration test.

## TC-11.5 — `GET /nodes/{id}` — found and not-found

```bash
curl -s http://localhost:8000/nodes/2
```
```json
{"id":2,"name":"Alice","node_type":"Person","props":{"role":"CEO"},"weight":1.0,"external_id":"e1","full_context":"...","embed_context":"Alice, CEO at Acme Corp","image_url":null}
```

```bash
curl -s -w "\n%{http_code}" http://localhost:8000/nodes/9999
```
```json
{"code":"not_found","error":"node 9999 not found"}
```
`404`

**⚠️ Critical gotcha, confirmed by direct testing**: numeric node IDs are **CSR array indices, reassigned on every `/delta/merge`**. A node ID captured before a merge (even for an unrelated ingest elsewhere in the graph) can point to a completely different node — or 404 — after the next merge. Only `external_id` (set at ingest time) is stable. **Never hardcode/cache a numeric `id` across a merge boundary in test code or client integrations.**

## TC-11.6 — `GET /edges` search

```bash
curl -s "http://localhost:8000/edges?from=2"
```

**Response — `200 OK`**
```json
{"edges":[{"from_id":2,"from_name":"Alice","to_id":4,"to_name":"Acme Corp","weight":1.0,"edge_type":"works_at"},{"from_id":2,"from_name":"Alice","to_id":3,"to_name":"Bob","weight":0.8,"edge_type":"manages"}],"count":2}
```

## TC-11.7 — `GET /edges` with no filter (rejected)

```bash
curl -s -w "\n%{http_code}" http://localhost:8000/edges
```

**Response — `400 Bad Request`**
```json
{"code":"bad_request","error":"at least one filter required: from, to, or type"}
```
