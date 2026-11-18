# linkingmem-agent

Long-term memory for AI agents, stored in **one embedded file** — no server, no
external vector DB. Built on [`linkingmem`](../../crates/linkingmem-py), the
vector + graph database SDK (which itself never embeds; embedding happens here).

```bash
pip install 'linkingmem-agent[local]'     # + local SentenceTransformers embedder
# or: pip install 'linkingmem-agent[openai]' / '[voyage]' / bring your own embedder
```

```python
from linkingmem_agent import Memory

mem = Memory("agent.lmem", user_id="u1")

mem.remember("User prefers black coffee, no sugar", entities=["coffee"], importance=0.8)
mem.remember("User's espresso machine broke last week", entities=["coffee", "espresso machine"])

for m in mem.recall("what should I offer the user to drink?", k=3):
    print(f"{m.score:.2f} {'(via graph) ' if m.via_graph else ''}{m.text}")

prompt_context = mem.context("drinks", k=5)        # bullet list for your LLM prompt
mem.forget(older_than=90 * 24 * 3600)               # TTL cleanup in scope
```

## Concepts

| | |
|---|---|
| **Scope** | `user_id`, `agent_id`, `session_id` — set as defaults on `Memory(...)`, override per call, or `mem.scoped(user_id=...)`. `remember` stores all three; `recall`/`list`/`forget` filter by user + agent, and by session only when passed explicitly. Scopes never leak into each other — not even through graph links. |
| **Dedup** | Default `dedup="exact"`: identical text (after case / whitespace / Unicode normalisation) in the same scope is merged instead of stored twice (`item.event == "duplicate"`). `dedup="semantic"` also merges at cosine ≥ `dedup_threshold` — **use with care**: embeddings score "likes" vs "dislikes" or "June" vs "July" at 0.95–0.99, so semantic merging can drop real facts. `dedup="off"` always stores. |
| **Graph** | `entities=[...]` (or an `extractor=` function) links memories to shared entity nodes. `recall(hops=1)` follows these links, so related memories surface even when their wording differs (`item.via_graph`); use `seed_k < k` to leave room for them. Memories in one session are chained in time order; `recall(expand=["session"])` follows that chain to neighbouring memories. |
| **Ranking** | hybrid relevance (similarity + graph proximity + entity degree) + `recency_weight`·recency (half-life `recency_half_life`, default 30 days) + `importance_weight`·importance. |

## Embedders

```python
from linkingmem_agent import Memory, SentenceTransformerEmbedder, OpenAIEmbedder, VoyageEmbedder, FunctionEmbedder

Memory("a.lmem")                                              # default: BAAI/bge-small-en-v1.5 (English)
Memory("a.lmem", SentenceTransformerEmbedder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))  # Vietnamese & 50+ languages
Memory("a.lmem", OpenAIEmbedder("text-embedding-3-small"))
Memory("a.lmem", VoyageEmbedder("<voyage model>"))
Memory("a.lmem", FunctionEmbedder(my_fn, dim=768, name="my-model"))
```

The embedder name and dimension are recorded in the file; reopening with a
different one raises `EmbedderMismatchError` instead of silently mixing vector spaces.

## Develop

```bash
cd sdk/python
uv venv && uv pip install -e ../../crates/linkingmem-py -e '.[test]'
uv run pytest
```
