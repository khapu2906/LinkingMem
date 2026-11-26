# LinkingMem v2 — Architecture Plan

> Status: **draft** · 2026-11-10
> Supersedes the server-first direction in [roadmap.md](./roadmap.md).

## 1. Direction

v1 is a server-centric graph-RAG system (axum server + Python plugins + Gemini).
v2 splits it into **two SDKs** on top of one engine:

| Layer | Name | What it is |
|---|---|---|
| Engine | **`linkingmem-core`** (Rust) | Embedded vector + graph database — "SQLite for vector + graph". In-process library, single file, ACID, no server, **no model**. |
| SDK 1 — database | **`linkingmem`** (Python, Node.js) | Thin bindings over core, used like `sqlite3`: nodes, edges, vectors, props, search, BFS, filters, transactions. Callers bring their own vectors. |
| SDK 2 — agent memory | **`linkingmem-agent`** (Python, Node.js) | AI-agent memory built on SDK 1: remember / recall / forget / consolidate, scopes, pluggable embedder + LLM, dedup, decay. |
| (optional) | `linkingmem-server` | Thin axum wrapper over core, for people who want v1-style HTTP access. |

### Package names (all verified free on 2026-11-10 — register before first release)

| | Python (PyPI) | Node.js (npm) | Rust (crates.io) |
|---|---|---|---|
| Engine | — | — | `linkingmem-core` |
| SDK 1 — database | `linkingmem` | `linkingmem` (+ `@linkingmem/core`) | — |
| SDK 2 — agent memory | `linkingmem-agent` → `import linkingmem_agent` | `@linkingmem/agent` (+ `linkingmem-agent`) | — |

`linkingmem` already says "memory", so the agent SDK is `-agent`, not `-memory`.
`tether` was considered but is taken on npm.

```
┌──────────────────────────────────────────────┐
│  linkingmem-agent  (Python first, Node later)│
│  remember · recall · forget · consolidate    │
│  Embedder / LLM protocols, scopes, decay     │
└──────────────────────┬───────────────────────┘
                       │ uses
┌──────────────────────▼───────────────────────┐
│  linkingmem  (Python / Node bindings)        │
│  open · read/write tx · search · bfs · filter│
└──────────────────────┬───────────────────────┘
                       │ PyO3 / napi-rs / C ABI
┌──────────────────────▼───────────────────────┐
│  linkingmem-core  (Rust)                     │
│  single-file DB · transactions · HNSW ·      │
│  adjacency · properties · filters · BFS      │
└──────────────────────────────────────────────┘
```

### Core principle

**The engine knows nothing about models.** Callers pass vectors in; the engine
never calls an embedder or an LLM. Everything with "memory" semantics —
importance, decay, dedup, summarisation, entity resolution — lives in
`linkingmem-agent`. SDK 1 (`linkingmem`) never embeds either.

`linkingmem-core` must not depend on `tokio`, `axum`, `reqwest`, `hyper`, or
any HTTP / async runtime.

## 2. Repository layout (target)

```
Cargo.toml                    # [workspace]
crates/
  linkingmem-core/            # embedded engine (lib)
  linkingmem-server/          # axum wrapper (bin) — v1 api/, middleware/, metrics
  linkingmem-py/              # SDK 1, Python: PyO3 → `linkingmem` wheel (maturin)
  linkingmem-node/            # SDK 1, Node.js: napi-rs → `linkingmem` npm (later)
  linkingmem-capi/            # C ABI (later)
sdk/
  python/                     # SDK 2, Python: `linkingmem-agent` (pure Python)
  node/                       # SDK 2, Node.js: `@linkingmem/agent` (later)
core/                         # v1 — frozen, kept building until server is ported
plugins/                      # v1 — becomes SDK embedder/LLM adapters
```

## 3. `linkingmem-core`

### 3.1 Data model

```
Node  { id: u64, label: String, props: Props, vector: Option<Vec<f32>> }
Edge  { id: u64, from: u64, to: u64, label: String, weight: f32,
        props: Props, vector: Option<Vec<f32>> }
Props = ordered map<String, Value>   // Value: null|bool|i64|f64|string|bytes|list|map
```

Changes vs v1 `NodeInfo` / `EdgeInfo`:
- IDs `u32` → **`u64`** (v1 `instance_id << 24` caps at ~16M nodes per instance).
- Fixed fields (`name`, `full_context`, `embed_context`, `image_url`, …) become
  ordinary props. The engine does not interpret text.
- `weight` (degree importance) is computed by the engine and exposed as a
  read-only score input, not stored by the user.
- Optional `external_id` unique index stays (upsert by stable key).

A DB has one or more **vector spaces** (name + dim + metric), declared at
creation. A node/edge vector belongs to a space. This replaces v1's implicit
"one global dim" (and the CLIP 512 vs text 384 mismatch footgun).

### 3.2 Storage

| Concern | Choice | Notes |
|---|---|---|
| Metadata, props, adjacency, indexes, WAL | **`redb`** | Pure Rust, ACID, MVCC, single file, crash-safe. |
| Vectors | mmap segment(s) next to / inside the DB | Reuse v1 `vector/store.rs` layout. |
| ANN index | **mutable HNSW** (insert + tombstone delete + compaction) | Replaces `instant-distance`, which is build-once only. Evaluate `usearch` vs in-house. |
| Read-optimised graph | CSR snapshot + delta overlay | Reuse v1 `graph/csr.rs` + `delta.rs` idea (LSM): writes go to delta, background compaction rebuilds CSR. |

File: `agent.lmem` (+ `agent.lmem-vec` sidecar if vectors stay outside redb).

Concurrency model (SQLite-like): many readers, one writer; snapshot isolation
per read transaction. Multi-process access via file lock (v1 `fs2` pattern).

Alternative considered: **SQLite extension** (à la `sqlite-vec`). Much easier
distribution, but multi-hop traversal in SQL is slow and we lose control of the
storage layout. Rejected for core; may ship later as a thin adapter.

### 3.3 API sketch (Rust)

```rust
let db = LinkDb::open("agent.lmem", OpenOptions::default())?;
db.create_space("text", 384, Metric::Cosine)?;

let mut tx = db.begin_write()?;
let a = tx.put_node("memory", props!{"text": "User likes black coffee"},
                    Some(("text", &vec)))?;
let b = tx.upsert_node_by_key("entity:coffee", "entity", props!{}, None)?;
tx.put_edge(a, b, "mentions", 1.0, props!{}, None)?;
tx.commit()?;

let rx = db.begin_read()?;
let hits = rx.search(SearchQuery {
    space: "text",
    vector: &q,
    k: 10,
    filter: Filter::eq("user_id", "u1").and(Filter::gt("ts", t0)),
    expand: Expand { hops: 2, edge_labels: None, max_nodes: 50 },
    scoring: Scoring::balanced(),          // α·sim + β·proximity + γ·weight
})?;
```

Operations: `put/get/update/delete` node & edge, `neighbors`, `bfs`,
`search` (vector + filter + expand + score), `scan` by label/prop,
`compact`, `backup`, `stats`.

### 3.4 What is reused from v1

| v1 | v2 |
|---|---|
| `graph/csr.rs`, `bfs_expand`, scoring α/β/γ (`query.rs`) | **Port** to core read path. |
| `delta.rs` WAL + merge | **Port the design**; WAL moves into redb transactions. |
| `vector/store.rs` mmap | **Port.** |
| `vector/hnsw.rs` (`instant-distance`) | **Replace** with mutable HNSW. |
| `entity_resolution.rs`, `plugin.rs`, multihop | **Move to SDK.** |
| `api/`, `middleware/`, `metrics.rs`, `cache.rs`, `config.rs` | **Move to `linkingmem-server`.** |

## 4. `linkingmem-agent` (SDK 2)

### 4.1 Responsibilities

- **Write path**: text/messages → (optional LLM extraction of facts/entities)
  → embed → dedup / entity resolution against existing memories → store nodes
  + edges in core.
- **Read path**: query → embed → `core.search` with scope filter + graph
  expand → rerank by relevance × recency × importance → return memories
  (+ optional context string for prompts).
- **Lifecycle**: decay, forget (TTL / low importance), consolidate (merge
  duplicates, summarise episodic → semantic), conflict update ("used to like X,
  now likes Y").
- **Scopes**: `user_id`, `agent_id`, `session_id`, custom — stored as props,
  enforced via core filters.

### 4.2 Memory model on top of the graph

| Memory type | Graph representation |
|---|---|
| Episodic (events, messages) | `memory` node, `kind=episodic`, `ts`, linked `next` in time |
| Semantic (facts) | `memory` node, `kind=semantic`, linked `derived_from` → episodic |
| Entity | `entity` node keyed by `external_id`, linked `mentions` ← memories |
| Relation between entities | edge `entity → entity` with label + props |

### 4.3 API sketch (Python)

```python
from linkingmem_agent import Memory
from linkingmem_agent.embedders import SentenceTransformerEmbedder
from linkingmem_agent.llms import AnthropicLLM     # Phase 5

mem = Memory("agent.lmem",
             embedder=SentenceTransformerEmbedder("BAAI/bge-m3"),
             llm=AnthropicLLM())            # optional: extraction / consolidation

mem.remember("User likes black coffee", scope={"user_id": "u1"})
hits = mem.recall("favourite drink?", scope={"user_id": "u1"}, k=5)
mem.forget(older_than="90d", scope={"user_id": "u1"})
mem.consolidate(scope={"user_id": "u1"})
```

`Embedder` and `LLM` are protocols; v1 `plugins/` become adapters
(SentenceTransformers, CLIP, ONNX, Gemini, Anthropic, OpenAI…).

## 5. Phases

| Phase | Deliverable | Exit criteria |
|---|---|---|
| **0 — Scaffold** ✅ | Cargo workspace; `crates/linkingmem-core` with redb, data model, put/get/delete, transactions. v1 `core/` still builds. | Unit tests: CRUD, crash-recovery, reopen. |
| **1 — Graph** ✅ | Adjacency in redb, CSR snapshot + delta, `neighbors`, `bfs`, external_id upsert. | Port v1 `test_graph.rs`; traversal bench ≥ v1. |
| **2 — Vector** ✅ | Vector spaces, mutable HNSW w/ delete, filtered search, hybrid search + scoring. | Recall@10 ≥ 0.95 on bench ✅ (0.994 @ ef=32, 50k×128). |
| **2b — Vector perf** ✅ | Property index + filter planner, persisted HNSW. | 1%-filtered QPS ≥ 10× baseline ✅ (~350×); reopen without rebuild ✅ (17 s → 0.13 s). |
| *backlog* | Parallel bulk HNSW build, edge vectors, in-memory filter columns for non-selective filters. | |
| **3 — Python binding** ✅ | `linkingmem` wheel via maturin (PyO3 0.30, abi3 ≥ 3.11). | `maturin develop` + pytest green on macOS; CI builds on Linux + macOS. |
| **4 — Agent SDK MVP** ✅ | `linkingmem-agent` (Python): `remember / recall / forget`, scopes, embedder protocol (local default + OpenAI/Voyage adapters), dedup, entity links, session chains. | Example agent ✅ (real local model); 14 tests without model downloads ✅. LoCoMo baseline → 4b. |
| **4b — Eval baseline** | LoCoMo / LongMemEval harness (needs an LLM for answering + judging). | Baseline numbers in benchmark.md. |
| **5 — Agent lifecycle** | LLM extraction, consolidation, decay, conflict update. | Eval improves over Phase 4b baseline. |
| **6 — Server port** | `linkingmem-server` on core; v1 `core/` retired. | v1 integration tests pass against new server. |
| **7 — Node.js** 🚧 | SDK 1 `linkingmem` via napi-rs ✅ (local build only — prebuilt binaries per-platform are a follow-up), then SDK 2 `@linkingmem/agent` in TypeScript. | Same test matrix as Python (SDK 1 done; SDK 2 not started). |
| **8 — C ABI** | `linkingmem-capi` for Go / Swift / Java. | |

### Phase 1 notes (shipped)

- Adjacency tables store `(other, label, weight)` so traversal never decodes edge records.
- `GraphView` = immutable CSR + delta (added edges / removed ids / weight overrides),
  replayed from each commit's change log; merged into a new CSR when
  `delta_ops ≥ max(merge_min_ops, csr_edges / 8)`.
- Consistency: a `graph_gen` counter in `meta` is bumped per edge-changing commit;
  a reader only uses the cached view when its snapshot's gen matches, otherwise it
  builds one from its own snapshot. Proven by a randomized cache-vs-tables
  equivalence test and a concurrent reader/writer test.
- Bench (20k nodes / 100k edges, M-series, `cargo bench --bench traversal`):
  cached BFS is ~3–3.5× faster than reading redb tables
  (2 hops: 89 µs vs 308 µs; 3 hops: 192 µs vs 689 µs).
- Degree-based node weight (v1 `γ` term) moves to Phase 2 with scoring.

### Phase 2 notes (shipped)

- Spaces: `create_space(name, dim, Metric::{Cosine,Dot,L2})`; vectors stored in redb
  (`vectors` table, single file). Cosine vectors normalised on write; NaN/zero rejected.
- Index: in-house pure-Rust HNSW (heuristic neighbour selection), one per space, built at
  open and updated on every commit. **Decision: in-house over `usearch`** — no C++ toolchain,
  clean wheels/WASM later, and MVCC visibility needs slot-level control.
- Snapshot isolation for vectors: each slot has `[ins_gen, del_gen)`; index changes are
  applied *before* the storage commit tagged with the new `commit_gen` (invisible to all
  existing readers) and undone if the commit fails. Updates append + retire; deletes retire;
  compaction rebuilds from live slots when retired > max(1000, 25%).
- Search: `ReadTx::search(SearchQuery)` with `Filter` (label / eq / in / range / exists /
  and / or / not); exact brute force for small spaces or when filtered graph search cannot
  fill k.
- Hybrid: `ReadTx::hybrid_search(HybridQuery)` = search → BFS → `α·sim + β·proximity +
  γ·node_weight` (v1 presets). Filter applies to expanded nodes too (scope isolation).
  `node_weight = deg/(deg+8)` replaces v1's `deg/max_deg` (no global max needed).
- Not yet: edge vectors (v1 edge HNSW), `WriteTx::search` over uncommitted vectors.
- Benchmarks and findings: [benchmark.md](./benchmark.md).

### Phase 2b notes (shipped)

- `create_index(key)` / `drop_index` / `indexes()`; entries `(key, value, node)` in
  `prop_idx`, maintained on insert / upsert / set / merge / delete, backfilled on create.
  Values use an order-preserving encoding; integral floats encode as ints so the index
  agrees with `Filter`'s loose numeric equality. Lists / maps / NaN are not indexed.
- `find_nodes(&Filter)` — SQL-`WHERE`-like lookup using indexes when possible.
- Planner: Label / Eq / In / Range on indexed keys, And (intersect, residual check for
  unindexed parts), Or (union if all children plannable). Selective → exact scan over
  candidates via the index's version chain (snapshot-correct); otherwise filtered HNSW.
- HNSW snapshot (`hnsw_snap` table): written by `LinkDb::checkpoint()` and on drop
  (`Options::checkpoint_on_close`). Live slots store a vector hash (vectors stay in the
  `vectors` table), retired slots store vectors inline. Loaded only when its generation
  equals the current `commit_gen` and every hash matches; otherwise rebuilt and
  immediately re-checkpointed (crash-safe by construction).

### Phase 3 notes (shipped)

- Crate `crates/linkingmem-py` → Python package `linkingmem` (native module
  `linkingmem._native`, typed via `_native.pyi`, `py.typed`). One abi3 wheel per platform
  for CPython ≥ 3.11 (3.11 is the first limited-API version with the buffer protocol,
  needed for zero-copy NumPy input; 3.10 is EOL since Oct 2026).
- API mirrors `sqlite3`: `lm.open(path, **options)` → `Database`; `db.write()` /
  `db.read()` transactions as context managers (commit on success, rollback on error);
  `db.search` / `db.hybrid_search` shortcuts release the GIL.
- Ids are `int`, props are `dict` (None/bool/int/float/str/bytes/list/dict), vectors are
  lists, `array.array` or NumPy float32/float64. Filters: `Filter.eq(...) & Filter.gte(...)`,
  `~f`, `|`, or dict shorthand `{"user_id": "u1", "tag": ["a", "b"]}`.
- Exceptions: `LinkingMemError` ⊃ `NotFoundError`, `ConflictError`, `InvalidVectorError`,
  `TransactionClosedError`.
- Core change: `LinkDb::begin_read_owned` / `begin_write_owned` (transactions holding an
  `Arc<LinkDb>`) so bindings need no lifetimes.
- Overhead (20k × 128, Python loop): 75 µs/query unfiltered, 35 µs with a 1 % indexed
  filter, ingest ≈ 4.1k nodes/s.

### Phase 4 notes (shipped)

- Package `sdk/python` → `linkingmem-agent` (pure Python, depends on `linkingmem`).
  Extras: `[local]` SentenceTransformers (default embedder `paraphrase-multilingual-MiniLM-L12-v2` — Vietnamese + English, chosen on the bilingual scenario + LoCoMo benchmarks),
  `[openai]`, `[voyage]`; any object with `name`/`dim`/`embed()` works
  (`embed_query()` optional).
- `Memory(path | db=, embedder, user_id=, agent_id=, session_id=, ...)`:
  `remember` / `remember_many` (one embedding batch, one transaction), `recall`
  (`k`, `seed_k`, `hops`, `kinds`, `where`, `min_score`, `scoring`), `context()` for
  prompts, `get` / `list` / `count` / `update` (re-embeds) / `forget` (id, `older_than`,
  `before`, `where`, `all=True`) / `clear`, `scoped(...)` views.
- Scope rules: writes store user/agent/session; reads filter by user + agent and by
  session only when passed explicitly. Entities are per owner scope, so graph links
  never bridge users.
- Dedup: normalised-text hash (indexed) + cosine ≥ 0.95 against the scope, plus
  intra-batch; duplicates merge importance (max) and metadata.
- Recall expands through `expand=("entities",)` by default (memory → entity → memory
  = 1 memory hop) and optionally `"session"` (`next` chain, 1 edge = 1 memory hop);
  session chains keep time order and are repaired on forget. Score = hybrid
  relevance + 0.1·recency (30-day half-life) + 0.1·importance.
- The embedder name + dim are stored in a config node; mismatches raise
  `EmbedderMismatchError`.

### Phase 5 notes (in progress)

- `Memory(llm=...)`. The `LLM` protocol is `name` + `complete(system, user, *, max_tokens)`.
  Adapters: `OpenAICompatibleLLM` (stdlib HTTP, any `/chat/completions`), `AnthropicLLM`
  (`[anthropic]` extra), `FunctionLLM`.
- `learn(content | chat, created_at=, keep_raw=, candidates=5)` makes two calls:
  1. **Extract** self-contained facts with entities and importance (prompt in `learning.py`).
  2. **Reconcile** every new fact against the top-`candidates` similar *active* facts in
     the owner scope, choosing `add` / `update` / `skip`. Exact-text duplicates are skipped
     without calling the LLM. The model sees only numbered candidates, and unknown numbers
     are dropped.
- Facts are `kind="fact"` memories, not chained into the session timeline.
- An update stores the new fact, sets `superseded_by` and `valid_to` on the old one, and
  adds an edge `new -supersedes-> old`. `recall` and `list` hide superseded facts unless
  `include_superseded=True`. `history(id)` returns the version chain. Deleting the newer
  version un-supersedes the old one.
- `keep_raw=True` stores the content as an episodic memory linked by `fact -derived_from-> episode`.
- Still open: `consolidate()` (merge or summarise clusters of facts), importance decay.

### Phase 7 notes (in progress — SDK 1 only)

- `crates/linkingmem-node` (napi-rs 3.16, package `linkingmem` on npm). Same shape as
  `linkingmem-py`: `Database`, `ReadTransaction`/`WriteTransaction`, `Filter`,
  plus plain `JsNode`/`JsEdge`/`JsHit`/`JsVisit`/`JsScored`/`JsSpace` objects — but
  idiomatic JS instead of a 1:1 port:
  - `new Database(path, options?)` (not a Python-style `open()`), synchronous methods
    (like `better-sqlite3`); no implicit commit/rollback on drop — call one explicitly.
  - Every id / weight / score crosses the boundary as a plain `number` (safe integer,
    exact to 2^53-1); node/edge props are a `Json` TS union (`null | boolean | number |
    string | Json[] | {[key: string]: Json}`) — **raw bytes are not supported as a prop
    value** in this binding (no JSON equivalent), unlike the Python binding.
  - Vectors accept `number[] | Float32Array | Float64Array` (an `Either3`); napi-rs
    camelCases Rust `snake_case` names for JS automatically (`get_node` → `getNode`).
  - `#[napi(factory)]` / `#[napi(constructor)]` methods must return `Self` or a bare
    `Result<Self>` — a **type alias** for `Result` breaks napi-derive's codegen (it
    inspects the written token, not the resolved type), so the crate imports `napi::Result`
    un-aliased. The same applies to parameter types: a private `type VectorArg = Either3<...>`
    alias produced an unresolved `VectorArg` reference in the generated `.d.ts` — the
    `Either*` union must be spelled out at every `#[napi]`-attributed signature (a
    non-`#[napi]` helper fn can still use the alias internally).
  - The dynamic `Json` type is a hand-written wrapper around `serde_json::Value`
    (`napi`'s `serde-json` feature) rather than `napi::bindgen_prelude::Object` — this
    keeps prop/filter-value conversion in plain Rust instead of per-key `Object::get`
    calls, with one cost: `.d.ts` typegen doesn't call `TypeName::type_name()` for a
    custom type, it emits the literal Rust type name as a TS reference, so the `Json`
    union itself has to be injected via the `napi.dtsHeader` key in `package.json`.
  - `npm run build` runs `napi build --platform --release`, producing `index.js` +
    `index.d.ts` + a platform-named `.node` (only the local platform is built — CI
    builds macOS + Linux; prebuilt binaries for every target plus `optionalDependencies`
    publishing is a follow-up, same gap as documented for `linkingmem-py`'s wheels).
  - `test/*.test.js` (Node's built-in `node:test`) exercises the compiled addon
    end-to-end: graph CRUD, filtered + hybrid search, `Filter` combinators, error
    tagging (`[NotFoundError]` / `[TransactionClosedError]` prefixes on the thrown
    `Error.message`, since napi's `Status` enum isn't user-extensible), and reopen
    persistence.
  - Not started: SDK 2 (`@linkingmem/agent` in TypeScript).

## 6. Open questions

- Vectors inside redb (current) vs sidecar mmap file — snapshot load is already 0.13 s at 50k; revisit at ≥ 1M.
- Licensing of the new crates / packages (names decided — see §1).
