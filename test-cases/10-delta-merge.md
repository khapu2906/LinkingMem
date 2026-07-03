# Test Case: `POST /delta/merge`

Force an immediate rebuild of the base CSR graph + HNSW indexes from the
pending delta buffer. Normally triggered automatically at `DELTA_MERGE_THRESHOLD`
(default 500 entries); this endpoint forces it early — useful for tests and
for making freshly-ingested data immediately searchable via HNSW (delta
entries are found via a slower linear scan until merged).

## TC-10.1 — Happy path

```bash
curl -s -X POST http://localhost:8000/delta/merge
```

**Response — `200 OK`**
```json
{"status": "merge complete"}
```

**Assertion**: after this call, `GET /graph/stats` should show `delta_nodes: 0`, `delta_edges: 0`, `delta_pending_merge: false`, and `nodes`/`edges` counts increased by whatever was pending.

## TC-10.2 — Merge with nothing pending (no-op)

```bash
curl -s -X POST http://localhost:8000/delta/merge
curl -s -X POST http://localhost:8000/delta/merge   # immediately again
```

**Expected**: both calls return `200 OK` with `{"status": "merge complete"}` — merging an empty delta is a safe no-op, not an error.

## TC-10.3 — ⚠️ Real incident: a broken embedding crashes this endpoint

During this test pass, a bug in `POST /import/graph` (fixed — see
[12-import-graph.md](12-import-graph.md)) inserted delta entries with
zero-length embedding vectors. Calling `/delta/merge` afterward caused a
**Rust panic**, not a clean HTTP error:

```
thread 'tokio-rt-worker' panicked at src/vector/store.rs:75:13:
assertion `left == right` failed: dimension mismatch in vector store write
  left: 0
 right: 512
```

The container did *not* crash entirely (the panic was isolated to one tokio
task), but the on-disk data directory was left in an inconsistent state
(`nodes.json` had more entries than `vectors.bin`), which then made **every
subsequent merge attempt fail** with a clean-but-permanently-blocking error:
```json
{"error": "merge failed: vectors.bin size mismatch: expected 18440 bytes, got 14344"}
```

**Regression test**: after the fix, repeat the exact steps that caused this
(import a node via `/import/graph`, then `/delta/merge`) and confirm:
1. No panic in `docker compose logs engine`.
2. `merge complete` is returned and logged with `merge complete: N nodes, M edges, M edge embeddings`.
3. `vectors.bin` size matches `node_count * dim * 4 + 8` bytes exactly (use `ls -la data/vectors.bin` and compare against `GET /graph/stats`'s `nodes` count).

This is exactly why this endpoint deserves its own file-write consistency
test in CI, not just a "does it return 200" smoke test — the *real* failure
mode here was silent data corruption that only surfaces on the *next*
unrelated request, not the request that caused it.
