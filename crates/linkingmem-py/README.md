# linkingmem (Python)

Embedded vector + graph database — single file, ACID transactions, no server.
Python bindings for [`linkingmem-core`](../linkingmem-core).

```python
import linkingmem as lm
from linkingmem import Filter as F

db = lm.open("agent.lmem")

with db.write() as tx:                       # commits on success, rolls back on error
    tx.create_space("text", 384, "cosine")
    tx.create_index("user_id")
    coffee = tx.upsert_node("entity:coffee", "entity", {"name": "coffee"})
    m = tx.insert_node("memory", {"text": "likes black coffee", "user_id": "u1", "ts": 1731200000},
                       vectors={"text": embed("likes black coffee")})
    tx.insert_edge(m, coffee, "mentions", weight=0.9)

hits = db.search("text", embed("favourite drink?"), k=5, filter={"user_id": "u1"})

with db.read() as rx:                        # consistent snapshot
    ranked = rx.hybrid_search("text", embed("favourite drink?"), k=5,
                              filter=F.eq("user_id", "u1") & F.gte("ts", 1700000000),
                              hops=1, scoring="balanced")
    for r in ranked:
        print(r.score, rx.get_node(r.node))
```

Vectors can be lists, `array.array`, or NumPy `float32`/`float64` arrays.

## Develop

```bash
cd crates/linkingmem-py
uv venv && uv pip install maturin pytest numpy
uv run maturin develop --release
uv run pytest
```
