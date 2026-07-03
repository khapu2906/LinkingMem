# Test Case: `POST /import/graph`, `POST /import/graph/upload`

Import entities/relations from a `GraphExport`-shaped JSON body (or an
uploaded file, JSON or NDJSON). **This endpoint had a critical bug, found
and fixed during this test pass** — see [Bug found](#bug-found-and-fixed-during-this-test-pass) below.
Every test case here was run against the **fixed** code.

## TC-12.1 — Happy path: import a new text entity + edge to an existing node

```bash
curl -s -X POST http://localhost:8000/import/graph \
  -H "Content-Type: application/json" \
  -d '{
    "version": "1",
    "exported_at": "2026-07-03T00:00:00Z",
    "stats": {"nodes": 1, "edges": 1},
    "nodes": [
      {"name": "Dave", "node_type": "Person", "props": {"role": "Designer"}, "full_context": "Dave is a product designer at Acme Corp."}
    ],
    "edges": [
      {"from": "Dave", "to": "Acme Corp", "edge_type": "works_at", "weight": 1.0, "full_context": "Dave works at Acme Corp as a designer."}
    ]
  }'
```

**Response — `200 OK`**
```json
{"nodes_added":1,"edges_added":1,"skipped_edges":0,"delta_size":7}
```

## TC-12.2 — Import via multipart file upload

```bash
cat > /tmp/import_test.json << 'EOF'
{
  "version": "1",
  "exported_at": "2026-07-03T00:00:00Z",
  "stats": {"nodes": 1, "edges": 0},
  "nodes": [{"name": "Eve", "node_type": "Person", "props": {"role": "Marketing Lead"}, "full_context": "Eve leads marketing at Acme Corp."}],
  "edges": []
}
EOF
curl -s -X POST http://localhost:8000/import/graph/upload -F "file=@/tmp/import_test.json"
```

**Response — `200 OK`**
```json
{"nodes_added":1,"edges_added":0,"skipped_edges":0,"delta_size":8}
```

## TC-12.3 — Import an **image** node (the exact bug regression test)

```bash
curl -s -X POST http://localhost:8000/import/graph \
  -H "Content-Type: application/json" \
  -d '{
    "version": "1",
    "exported_at": "2026-07-03T00:00:00Z",
    "stats": {"nodes": 1, "edges": 1},
    "nodes": [
      {"name": "Dog photo", "node_type": "Image", "props": {"subject": "dog"}, "full_context": "A photo of a dog.", "image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg"}
    ],
    "edges": [
      {"from": "Dog photo", "to": "Acme Corp", "edge_type": "mascot_of", "weight": 0.5, "full_context": "The dog is the mascot of Acme Corp."}
    ]
  }'
```

**Response — `200 OK`**
```json
{"nodes_added":1,"edges_added":1,"skipped_edges":0,"delta_size":2}
```

**Then merge and confirm no crash, and a real embedding was produced:**
```bash
curl -s -X POST http://localhost:8000/delta/merge
# engine logs: "merge complete: 6 nodes, 4 edges, 4 edge embeddings" — no panic

curl -s -X POST http://localhost:8000/query/image \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg", "question": "What is shown?"}'
```
```json
{
  "answer": "Three images are shown:\n\n1. **Dog photo** — A photo of a dog (which also serves as the mascot of Acm...",
  "subgraph": {"nodes": [
    {"name":"Dog photo","score":0.867,"vector_sim":1.000},
    {"name":"Ant photo","score":0.800,"vector_sim":1.000}
  ]}
}
```
`vector_sim: 1.000` for "Dog photo" — proves a **real** CLIP embedding was generated for the imported image (identical to the source image, as expected), not a zero/garbage vector. `score: 0.867 > 0.800` (Ant photo) because Dog photo also has an edge (`mascot_of` → Acme Corp) contributing `graph_proximity`.

## TC-12.4 — Skipped edge (unresolvable endpoint)

```bash
curl -s -X POST http://localhost:8000/import/graph \
  -H "Content-Type: application/json" \
  -d '{
    "version": "1", "exported_at": "2026-07-03T00:00:00Z", "stats": {"nodes": 0, "edges": 1},
    "nodes": [],
    "edges": [{"from": "Nonexistent Node", "to": "Acme Corp", "edge_type": "works_at", "weight": 1.0, "full_context": "..."}]
  }'
```

**Response — `200 OK`**
```json
{"nodes_added":0,"edges_added":0,"skipped_edges":1,"delta_size":0}
```
Confirmed: an edge referencing a name not in the graph (and not in this same import batch) is silently skipped, not an error. This is unaffected by the bug fix — it was already correct before.

## TC-12.5 — Duplicate name (node already exists, skipped silently)

Re-import a node with a name that already exists (e.g. "Alice" again):
```bash
curl -s -X POST http://localhost:8000/import/graph \
  -H "Content-Type: application/json" \
  -d '{"version":"1","exported_at":"2026-07-03T00:00:00Z","stats":{"nodes":1,"edges":0},"nodes":[{"name":"Alice","node_type":"Person","props":{},"full_context":"duplicate"}],"edges":[]}'
```

**Response — `200 OK`**
```json
{"nodes_added":0,"edges_added":0,"skipped_edges":0,"delta_size":0}
```
Confirmed: matched by `name` only (not `external_id`), skipped without error or merge. The fix's design runs this "already exists" filter *before* the embed step, so duplicate imports don't waste plugin calls — confirmed indirectly: no corresponding request appeared in `docker compose logs plugins`/`image` for this call.

---

## Bug found and fixed during this test pass

**Symptom**: `POST /import/graph` and `POST /import/graph/upload` always
returned `200 OK` and reported `nodes_added`/`edges_added` correctly — but
the **next** `POST /delta/merge` crashed with:
```
thread 'tokio-rt-worker' panicked at src/vector/store.rs:75:13:
assertion `left == right` failed: dimension mismatch in vector store write
  left: 0
 right: 512
```

**Root cause**: `apply_import()` in `core/src/api/handlers/export.rs`
inserted every imported node/edge into the delta buffer with a hardcoded
empty vector — `s.delta.add_node(info, vec![])` / `s.delta.add_edge(info, vec![])`
— regardless of `image_url`. Unlike `/ingest/json`, it never called
`/embed/text` or `/embed/image` at all. The zero-length vector caused no
problem until merge time, when `VectorStore::write()` asserted every vector
matches the fixed 512-dim size and panicked on the first zero-length one it
hit.

**Worse — data corruption**: the panic fired *after* `nodes.json` was
already saved with the new node count, but *before* `vectors.bin` finished
writing. This left the data directory permanently inconsistent
(`nodes.json`: 9 entries, `vectors.bin`: 7 vectors), which blocked every
subsequent merge attempt with `vectors.bin size mismatch` — a second,
different failure mode masking the first.

**Fix**: `apply_import()` now mirrors `/ingest/json`'s embed flow —
separates nodes into text/image groups by `image_url` presence, embeds text
nodes via a single batched `/embed/text` call and image nodes via
individual `/embed/image` calls, embeds edges via `/embed/text` on their
`embed_context`/`full_context`/`edge_type`, and only *then* adds everything
to the delta buffer with real vectors. A plugin failure (bad `image_url`,
plugin down) now returns a clean `502`/`503` from the import call itself —
**before** anything touches the delta buffer — instead of a delayed crash
on the next unrelated merge. See [CHANGELOG.md](../CHANGELOG.md) for the
full writeup.

**Recovery required**: the corrupted data directory could not be repaired
in place — it was reset (`rm data/*.json data/*.bin data/*.wal`) and
reseeded from scratch. If this happens in a real deployment, the same
reset-and-reseed (or restore from the last known-good `/export/graph`
snapshot, if one was taken before the corruption) is the only path back,
since the WAL (`delta.wal`) at the time of the crash still contained the
same broken zero-vector entries and would just reproduce the corruption on
replay.

**Test coverage gap this exposed**: no existing test (`core/tests/*.rs`)
covered a full `/import/graph` → `/delta/merge` round trip. All existing
import tests apparently only checked the import call's own response, not
that the imported data survives a subsequent merge. TC-12.3 above is
exactly that missing round-trip test.
