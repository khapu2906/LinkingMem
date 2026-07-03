# Test Cases — AI Graph Engine (LinkingMem)

End-to-end API test cases captured from a real running stack (`docker compose up`,
CLIP mode: `EMBED_MODEL=clip-ViT-B-32`, `IMAGE_EMBED_BACKEND=clip`). Every
request/response pair in these files was actually executed against the live
engine — not hand-written examples — so they reflect real behavior, including
real scores, real error messages, and real edge cases found during testing
(see [12-import-graph.md](12-import-graph.md) for a bug found and fixed this way).

## Prerequisites

```bash
docker compose up -d --build
# wait for all 3 containers healthy:
docker compose ps
curl http://localhost:8000/health
```

- Engine: `http://localhost:8000`
- Text plugin: `http://localhost:8001`
- Image plugin: `http://localhost:8002`
- Auth: disabled (dev mode, `MASTER_KEY` unset) — no `Authorization` header needed for any request below.

## Seed data used across these test cases

All examples assume the graph has been seeded with:

```bash
curl -X POST http://localhost:8000/ingest/json -H "Content-Type: application/json" -d '{
  "entities": [
    {"id": "img_ant", "name": "Ant photo", "type": "Image", "props": {"subject": "insect"}, "full_context": "A macro photo of a carpenter ant", "image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg"},
    {"id": "img_cat", "name": "Cat photo", "type": "Image", "props": {"subject": "cat"}, "full_context": "A photo of a domestic cat", "image_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cat_November_2010-1a.jpg/960px-Cat_November_2010-1a.jpg"}
  ],
  "relations": []
}'

curl -X POST http://localhost:8000/ingest/json -H "Content-Type: application/json" -d '{
  "entities": [
    {"id": "e1", "name": "Alice", "type": "Person", "props": {"role": "CEO"}, "full_context": "Alice is the CEO of Acme Corp, overseeing strategy and operations since 2018.", "embed_context": "Alice, CEO at Acme Corp"},
    {"id": "e2", "name": "Bob", "type": "Person", "props": {"role": "CTO"}, "full_context": "Bob is the CTO of Acme Corp, leading the engineering team since 2019.", "embed_context": "Bob, CTO at Acme Corp"},
    {"id": "e3", "name": "Acme Corp", "type": "Company", "props": {"industry": "technology"}, "full_context": "Acme Corp is a technology company based in Silicon Valley, founded in 2010.", "embed_context": "Acme Corp, Silicon Valley tech company"}
  ],
  "relations": [
    {"from": "e1", "to": "e3", "type": "works_at", "weight": 1.0, "full_context": "Alice has worked at Acme Corp as CEO since 2018.", "embed_context": "Alice is CEO at Acme Corp"},
    {"from": "e2", "to": "e3", "type": "works_at", "weight": 1.0, "full_context": "Bob has worked at Acme Corp as CTO since 2019.", "embed_context": "Bob is CTO at Acme Corp"},
    {"from": "e1", "to": "e2", "type": "manages", "weight": 0.8, "full_context": "Alice manages Bob as part of the executive team.", "embed_context": "Alice manages Bob"}
  ]
}'

curl -X POST http://localhost:8000/delta/merge
```

Resulting node IDs (fresh reset, sequential allocation — **not stable across
future merges**, only `external_id` is; see [Known gotchas](#known-gotchas)):

| id | name | type | external_id |
|----|------|------|-------------|
| 0 | Ant photo | Image | img_ant |
| 1 | Cat photo | Image | img_cat |
| 2 | Alice | Person | e1 |
| 3 | Bob | Person | e2 |
| 4 | Acme Corp | Company | e3 |

**Capture timeline disclaimer**: these test cases were captured progressively
against one running stack over the course of a real testing session, not all
from one single fresh snapshot. Some captures (e.g. in
[01-query-text.md](01-query-text.md), [04-query-image.md](04-query-image.md))
show only the 5 base nodes above; others captured later also show a 6th node
("Dog photo", `id: 5`) added while testing the import bug fix in
[12-import-graph.md](12-import-graph.md). Where this matters for a specific
test case, it's called out inline. If you reproduce these against a truly
fresh reset, expect *some* node counts/IDs to differ from what's pasted here
— the important parts to verify are the status codes, response shapes, score
formulas, and the specific gotchas called out in each file, not exact byte-
for-byte match on every number.

## Test case index

| # | File | Endpoint |
|---|------|----------|
| 1 | [01-query-text.md](01-query-text.md) | `POST /query/text` |
| 2 | [02-query-vector.md](02-query-vector.md) | `POST /query/vector` |
| 3 | [03-query-node.md](03-query-node.md) | `POST /query/node` |
| 4 | [04-query-image.md](04-query-image.md) | `POST /query/image` |
| 5 | [05-query-multihop.md](05-query-multihop.md) | `POST /query/multihop` |
| 6 | [06-query-legacy.md](06-query-legacy.md) | `POST /query` |
| 7 | [07-ingest-text.md](07-ingest-text.md) | `POST /ingest/text` |
| 8 | [08-ingest-json.md](08-ingest-json.md) | `POST /ingest/json` |
| 9 | [09-export-graph.md](09-export-graph.md) | `GET`/`POST /export/graph` |
| 10 | [10-delta-merge.md](10-delta-merge.md) | `POST /delta/merge` |
| 11 | [11-management.md](11-management.md) | `/health` `/metrics` `/graph/stats` `/nodes` `/nodes/{id}` `/edges` |
| 12 | [12-import-graph.md](12-import-graph.md) | `POST /import/graph`, `POST /import/graph/upload` — **includes a real bug found + fixed during this test pass** |

## Known gotchas

- **Numeric `id` is not stable across merges** — it's the CSR array index,
  reassigned every time `/delta/merge` runs. Only `external_id` (set at
  ingest time) survives merges unchanged. Don't hardcode numeric IDs in
  anything beyond a single test run between merges.
- **CLIP mode threshold**: this stack runs `CONTEXT_MIN_SCORE=0.15` (not the
  0.3 text-mode default) because CLIP cross-modal similarity runs
  structurally lower than text-to-text similarity. If you rebuild against a
  non-CLIP (`caption` mode) stack, expect different absolute score values.
  Relative ranking (which node scores highest) should stay consistent.
  See [`docs/ALGORITHMS.md`](../docs/ALGORITHMS.md) §3.
- **First request after a cold start is slow** — model warmup already
  happens at container startup (not per-request), but the *first* LLM call
  to a cold `code_combo`/OpenAI-compatible endpoint can add a few seconds of
  connection setup. `llm_ms` in `stats` typically dominates `total_ms` for
  any query with `llm_generate=true` (the default) — often 5–13s per the
  captures in this repo, entirely LLM latency, not engine overhead
  (`embed_ms` is consistently under 200ms).
