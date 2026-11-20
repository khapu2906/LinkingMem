# LinkingMem v2 — Benchmark & Evaluation Plan

> Status: **living document** · started 2026-11-10
> Companion to [v2-architecture.md](./v2-architecture.md).

LinkingMem is measured at three levels; each answers a different question.

| Level | Question | Harness |
|---|---|---|
| 1. Engine (`linkingmem-core`) | Fast, correct, durable? | `cargo bench` (micro) + `recall` binary (ANN) |
| 2. Hybrid retrieval | Does graph expansion beat vector-only retrieval? | multi-hop QA eval (Phase 3+, via Python binding) |
| 3. Agent memory (`linkingmem-agent`) | Does an agent remember, update and forget correctly? | LoCoMo, LongMemEval (Phase 4+) |

## 1. Engine

### 1a. Vector (ANN)

**Metrics**
- Recall@k vs QPS **curve** over `ef` (never a single point); ground truth = exact brute force.
- Latency p50 / p99, single-thread and multi-thread.
- Ingest throughput, reopen time (index rebuild), file size, RAM.
- **Filtered search** at 50% / 10% / 1% selectivity — the memory use case always filters by scope (`user_id`).
- **Streaming churn**: recall after deleting X% and inserting X% (memory forgets constantly).

**Datasets**
| Dataset | Dim | Metric | Why |
|---|---|---|---|
| Synthetic Gaussian mixture | any | cosine | quick, no download; `--noise` controls difficulty |
| SIFT1M | 128 | L2 | comparability with ann-benchmarks |
| GloVe-100 | 100 | angular | text-like, hard |
| GIST1M | 960 | L2 | high-dim stress |
| dbpedia-openai-1M / Cohere Wikipedia | 1536 / 768 | cosine | real LLM embeddings |
| big-ann-benchmarks filtered & streaming tracks | — | — | standard filtered / churn workloads |

**Reference tools**: ann-benchmarks, VectorDBBench, big-ann-benchmarks.

### 1b. Graph
- k-hop BFS throughput/latency (1–3 hops), label-filtered traversal.
- Mixed read/write: traversal latency while the delta grows; merge cost.
- Degree distribution matters: random graphs vs **power-law** (SNAP LiveJournal, Pokec, Twitter).
- Standard workloads: LDBC SNB Interactive, LDBC Graphalytics (BFS).

### 1c. Embedded-DB properties
- Write throughput: single-op vs batched, at equal durability (fsync) settings.
- Crash safety: kill -9 mid-commit → reopen → no committed data lost, no corruption (fuzzed).
- Cold open time; reader/writer contention; file size after deletes + `compact()`.

## 2. Hybrid retrieval
- Recall@k, nDCG@10, MRR on gold documents / nodes.
- **Ablations**: vector-only vs vector+1-hop vs vector+2-hop; α/β/γ presets.
- Datasets: HotpotQA, 2WikiMultiHopQA, MuSiQue, MultiHop-RAG.
- Also: end-to-end latency and **context tokens** sent to the LLM.

## 3. Agent memory SDK (`linkingmem-agent`)
- **LoCoMo** — very long multi-session conversations; single-hop, multi-hop, temporal, open-domain questions. Mem0 / Zep report on it.
- **LongMemEval** — information extraction, multi-session reasoning, temporal reasoning, **knowledge updates**, **abstention**.
- Metrics: answer accuracy (LLM-as-judge; F1/BLEU for LoCoMo), add/recall latency, tokens per query, LLM cost of extraction/consolidation, memory growth.
- Baselines: full-context (accuracy ceiling), vector-only RAG, Mem0, Zep/Graphiti, Letta.

## Methodology rules
1. Pin hardware + versions in every report; distinguish warm vs cold cache.
2. Compare at **equal recall** (speed) and **equal durability** (writes).
3. Embedded peers: sqlite-vec, LanceDB, Chroma, Qdrant local mode; hnswlib / FAISS as ANN upper bound; SQLite recursive CTE / DuckDB for graph; LinkingMem v1.
4. Repeat runs, report distributions.
5. Commit scripts + dataset versions so results are reproducible.

## Harness layout

```
crates/linkingmem-core/benches/   # criterion micro-benches (traversal.rs)
crates/linkingmem-bench/          # `recall` binary: end-to-end ANN through LinkDb
bench/ann/   (Phase 3)            # Python harness via binding, peer comparisons
bench/eval/  (Phase 4–5)          # SDK on LoCoMo / LongMemEval, hybrid ablations
```

### Running

```bash
# micro: graph traversal (cached CSR vs on-disk tables)
cargo bench -p linkingmem-core --bench traversal

# ANN: synthetic
cargo run --release -p linkingmem-bench --bin recall -- --n 50000 --dim 128

# ANN: SIFT1M (fvecs from http://corpus-texmex.irisa.fr/)
cargo run --release -p linkingmem-bench --bin recall -- \
    --base sift_base.fvecs --query sift_query.fvecs --metric l2 --n 1000000

# flags: --k --ef 16,32,64 --selectivity 0.5,0.1,0.01 --churn 0.3
#        --m 16 --ef-construction 200 --batch 10000 --noise 1.0
```

## Results log

### 2026-11-10 — Phase 2 baseline (Apple Silicon laptop, external SSD)

`recall --n 50000 --dim 128 --queries 200` · synthetic, 256 clusters, σ=1 · cosine · m=16, efC=200 · single-thread, end-to-end through `LinkDb` (redb snapshot + filter + index).

**Build**
| metric | value |
|---|---|
| ingest (nodes + vectors + index) | 16.8 s (≈3.0k vec/s) |
| reopen (index rebuild) | 17.0 s |
| file size | 67.4 MB |

**Recall vs QPS**
| ef | recall@10 | QPS | p50 | p99 |
|---|---|---|---|---|
| 16 | 0.952 | 21.2k | 44 µs | 117 µs |
| 32 | 0.994 | 15.3k | 64 µs | 104 µs |
| 64 | 0.9995 | 9.7k | 101 µs | 245 µs |
| 128 | 1.000 | 5.2k | 182 µs | 354 µs |

**Filtered (ef=128)**
| selectivity | recall@10 | QPS | p50 | p99 |
|---|---|---|---|---|
| 50% | 1.000 | 1.35k | 0.7 ms | 2.7 ms |
| 10% | 1.000 | 269 | 3.7 ms | 4.9 ms |
| 1% | 1.000 | 41 | 23.9 ms | 38.6 ms |

**After 30% churn** (15k deletes + 15k inserts, compaction triggered): recall unchanged (0.964 @ ef=16, 0.9995 @ ef=64), QPS unchanged.

Graph micro-bench (Phase 1): cached BFS 3–3.5× faster than on-disk tables (2 hops: 89 µs vs 308 µs, 20k nodes / 100k edges).

### 2026-11-10 — Phase 2b: property index + filter planner + persisted HNSW

Same machine/config (`recall --n 50000 --dim 128 --queries 200`), index on `bucket`
(`--no-index` for the baseline column). Filtered runs use ef=128.

| selectivity | no index (QPS) | indexed (QPS) | speed-up | strategy picked |
|---|---|---|---|---|
| 1% | 38 | **13,466** (p50 70 µs) | ~350× | pre-filter exact scan |
| 5% | 136 | **2,050** | 15× | pre-filter exact scan |
| 10% | 251 | **1,067** | 4.3× | pre-filter exact scan |
| 15% | 367 | **691** | 1.9× | pre-filter exact scan |
| 25% | 586 | 529 | ≈ | filtered HNSW |
| 50% | 1,363 | 1,035 | 0.76× | filtered HNSW (+probe/sample overhead ≈ 0.2 ms) |

| metric | before (2) | after (2b) |
|---|---|---|
| reopen | 17.0 s (rebuild) | **0.13 s** (snapshot load) |
| close (checkpoint) | — | 0.10–0.13 s |
| file size | 67.4 MB | 83.9 MB (+ index entries + HNSW snapshot) |

Planner cost model (fitted): pre-filter costs ≈ 0.19 µs per candidate (index entry +
distance); filtered HNSW ≈ 0.4 ms / selectivity at this n. Break-even ≈
`0.7·√(ef·2m·n)` candidates (≈ 10k here). A 1024-entry probe plus a 64-node sample
estimate avoid wasting a full index scan on non-selective filters.

### 2026-11-11 — Phase 4b-1: LoCoMo retrieval, tier A (no LLM, $0)

`sdk/python/.venv/bin/python -I bench/eval/locomo_retrieval.py [--embedder …]` ·
LoCoMo-10 (sha256 `79fa87e9…`, CC BY-NC 4.0, downloaded on demand, not committed) ·
5,882 turns → one memory each · 1,982 questions with evidence labels · metric =
share of evidence turns returned by `Memory.recall` (R@k) and share of questions
with *all* evidence returned (Hit@k), categories 1–4 (adversarial separately).

| embedder | config | R@5 | R@10 | R@20 | Hit@10 |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 (current default) | vector | 0.353 | 0.444 | 0.542 | 0.398 |
| all-MiniLM-L6-v2 | graph, seed=k | 0.353 | 0.445 | 0.543 | 0.400 |
| all-MiniLM-L6-v2 | graph, seed=k/2 | 0.255 | 0.386 | 0.495 | 0.348 |
| **bge-small-en-v1.5** | vector | **0.486** | **0.581** | **0.684** | **0.525** |
| bge-small-en-v1.5 | graph, seed=k | 0.486 | 0.581 | 0.684 | 0.525 |
| bge-small-en-v1.5 | graph, seed=k/2 | 0.363 | 0.512 | 0.617 | 0.460 |

R@10 per category (bge-small, vector): single-hop 0.637 · temporal 0.679 ·
multi-hop 0.386 · open-domain 0.318 · adversarial 0.462. Recall latency p50 0.3–0.6 ms.

"graph" = heuristic entities (capitalised non-sentence-initial word runs, speaker
names and entities in > 5 % of turns dropped; 4,659 links) + `recall(hops=1)`.

**Takeaways**
1. The embedder dominates: same size (384-d), +0.137 R@10, multi-hop 0.25 → 0.39.
   The current default (`all-MiniLM-L6-v2`) is the weakest link.
2. Graph expansion over heuristic entities adds nothing (seed=k) or hurts (seed=k/2):
   expanded memories rarely outscore seeds, and when forced in they displace better
   vector hits. Entity quality is the bottleneck → LLM extraction (Phase 5), and test
   other link types (e.g. neighbouring turns in a session — evidence is often adjacent:
   `["D1:9", "D1:11"]`).
3. Multi-hop and open-domain remain weakest (< 0.4 R@10) — the categories graph
   linking is supposed to fix; this is the baseline Phase 5 must beat.

### 2026-11-11 — Phase 4b-1 follow-up: default embedder + session expansion ($0)

Default embedder switched to `BAAI/bge-small-en-v1.5`. New `recall(expand=…)` option
`"session"` follows the `next` chain (neighbouring turns, 1 memory hop per edge).

| config (bge-small) | R@5 | R@10 | R@20 | multi-hop R@10 | single-hop R@10 | adversarial R@10 |
|---|---|---|---|---|---|---|
| vector | **0.486** | **0.581** | **0.684** | **0.386** | 0.637 | 0.462 |
| session, seed=k | 0.486 | 0.580 | 0.684 | 0.384 | 0.637 | 0.462 |
| session, seed=k/2 | 0.423 | 0.573 | 0.667 | 0.330 | 0.649 | **0.601** |
| entities + session, seed=k/2 | 0.433 | 0.579 | 0.675 | 0.338 | **0.650** | 0.571 |
| vector + BGE query instruction | 0.479 | 0.585 | 0.681 | — | — | — |

**Takeaways**
1. At a fixed result budget k, no expansion beats plain vector overall: neighbours help
   adversarial (+0.14) and single-hop (+0.01) questions but displace multi-hop evidence.
   Graph links are a *trade*, not a free win, while they compete for the same k slots.
2. Next idea to test: attach neighbours as extra context *around* the top hits
   (sentence-window style) instead of competing for k — the metric must then count
   context tokens, not only k.
3. The BGE query instruction is neutral here → not used.
4. Defaults kept: `expand=("entities",)`, `seed_k=k` (≡ vector ranking unless links
   outscore seeds). Phase 5 (LLM-extracted entities/facts) must beat **R@10 0.581,
   multi-hop 0.386**.

### 2026-11-14 — Phase 4b-1 follow-up 2: sentence-window (`recall(window=n)`) ($0)

New: `recall(window=n)` attaches up to n session-neighbours around each hit
(`item.window`, merged excerpts in `context()`) — context that does not compete
for the k result slots. Compared against plain top-k **at equal word budget**:

| context budget | plain top-k | top-k + window |
|---|---|---|
| ~520–550 words | k=20 → **R 0.684** | k=5, w=2 → R 0.664 |
| ~680–790 words | k=30 → **R 0.734** (multi-hop 0.570) | k=10, w=1 → R 0.675; k=5, w=3 → 0.674 |
| ~1050 words | (k≈40 extrapolated ≥ 0.75) | k=10, w=2 → R 0.750 (multi-hop 0.529) |

**Takeaway:** on LoCoMo, at a fixed word budget, plain larger k beats windowing —
evidence is scattered across sessions, while windows add near-duplicate
neighbours. Keep `window=` as a coherence feature for prompt context (dialogue
excerpts read better than isolated turns — to be tested in 4b-2 answer accuracy),
not as a retrieval win. Graph/window ideas exhausted without an LLM; next gains:
LLM-extracted entities/facts (Phase 5) and answer-level eval (4b-2).

### 2026-11-19 — Tier B: bilingual feature scenarios ($0)

`sdk/python/.venv/bin/python -I bench/eval/scenarios.py [--embedder …] [--verbose]` ·
project-owned set `bench/eval/scenarios/v1.json` (reviewed 2026-11-19):
20-fact bank + 20 paraphrased questions + 8 unanswerable, 6 knowledge updates,
another user's bank (scope), 10 dedup pairs — each in English and Vietnamese.

| check | bge-small-en-v1.5 en | vi | multilingual-MiniLM-L12 en | vi |
|---|---|---|---|---|
| paraphrase recall@1 / @3 | 0.85 / 1.00 | **0.25 / 0.45** | 0.90 / 1.00 | 0.85 / 0.95 |
| abstention AUC | 0.99 | **0.44** | 1.00 | 0.94 |
| newer fact ranked first (n=6) | 0.83 | 0.67 | 0.50 | 0.67 |
| scope leaks (graph + window on) | 0 / 56 | 0 / 56 | 0 / 56 | 0 / 56 |
| wrong merges @ dedup 0.95 | **1** | **3** | 0 | 0 |
| LoCoMo R@10 (English) | **0.581** | — | 0.511 | — |

**Takeaways**
1. **Semantic dedup loses data**: bge-small scores "thích / không thích cà phê đen" 0.983,
   "con gái / con trai" 0.988, "14 June / 14 July" 0.967 — all merged at 0.95.
   → default changed to `dedup="exact"`; `"semantic"` is opt-in with a warning.
   Contradiction-aware merging needs an LLM (Phase 5).
2. **Vietnamese needs a multilingual embedder**: the English bge-small is near-random on
   Vietnamese (recall@1 0.25, abstention AUC 0.44). Multilingual-MiniLM: 0.85 / 0.94, at
   −0.07 LoCoMo R@10 in English. **Decision (2026-11-19): multilingual-MiniLM is the default**;
   English-only users can pass `BAAI/bge-small-en-v1.5`.
3. **Abstention is feasible from similarity alone** with a matching embedder (AUC ≥ 0.94):
   a per-embedder `min_score` can drop "nothing relevant" recalls.
4. **Knowledge updates are not solved by recency** (0.50–0.83): the old fact often matches
   the query better. Needs supersede links / conflict resolution (Phase 5).
5. Scope isolation held in every configuration (0 leaks).

### 2026-11-20 — Phase 4b-2 pilot: LoCoMo answer accuracy (LLM, free-tier router)

`bench/eval/locomo_qa.py --model gemini/gemini-3.5-flash-lite --per-category 20
--configs k10,k20,k10w1 --rpm 10`. 80 questions (20 each from categories 1–4, seed 7). The
same model answers and judges. Embedder: multilingual MiniLM. All 480 calls were served by
the pinned model, with no fallback. Input totalled about 1.6 M tokens: the router adds
~2.8k tokens to every request.

| config | judge acc | token F1 | ctx words | multi-hop | temporal | open-domain | single-hop | "Not mentioned" |
|---|---|---|---|---|---|---|---|---|
| k10   | 0.425 | 0.290 | 262 | 0.35 | 0.45 | 0.35 | 0.55 | 29/80 |
| k20   | **0.562** | **0.388** | 519 | 0.45 | 0.70 | 0.35 | 0.75 | 22/80 |
| k10w1 | 0.425 | 0.326 | 758 | 0.45 | 0.35 | 0.25 | 0.65 | 32/80 |

Reading (n=20 per cell, so ±~0.11 per category; only the gaps in the totals are meaningful):

1. **The bottleneck is retrieval, not the answer model.** At k10 the model replies
   "Not mentioned" to 36% of questions, meaning the evidence never reached the context.
   Doubling k to 20 lifts accuracy from 0.43 to 0.56, mostly on temporal and single-hop
   questions. This matches the evidence R@10 of ~0.51 from 4b-1.
2. **Windows don't pay for themselves.** k10w1 uses 1.5× the context of k20 and scores
   lower. Neighbour turns dilute the context instead of adding evidence. Keep
   `window=0` as the default.
3. **The judge is somewhat lenient.** 14 of 240 answers were marked CORRECT with
   token-F1 = 0, for example "Necklace with cross and heart" for "religious?". Treat
   absolute numbers as an upper bound. Compare configs only under the same judge, and
   use a stronger judge for the next run.
4. Next steps for higher accuracy: a better embedder or reranker for recall at small k,
   and LLM-extracted facts (Phase 5) so that one memory carries a whole fact instead of
   a conversational turn.

### Findings → next optimisations

1. ✅ *(fixed in 2b)* **Filtered search is the bottleneck** (1% selectivity: 41 QPS). Each candidate's filter
   decodes the node record from redb, and selective filters fall back to brute force over
   *all* slots. Fix (Phase 2b): secondary property index (start with equality on scope keys
   like `user_id`) + a query planner: *pre-filter* (index → candidate set → exact scan)
   when selective, in-graph filtering otherwise.
2. *(reopen fixed in 2b)* **Ingest / reopen ≈ 3k vec/s** at 128-d, efC=200 (HNSW insert
   dominates). Reopen now loads a snapshot. Still open: parallel bulk build for ingest.
4. Non-selective filters (≥ 25%) still decode the node record for every visited
   candidate. Option: keep indexed scalar props in a compact in-memory column per space
   so filtered HNSW checks membership without touching redb.
3. Unfiltered recall/QPS curve is healthy and stable under churn — no action needed before
   peer comparison.
