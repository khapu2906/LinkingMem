"""linkingmem-agent quickstart — runs fully offline after the first model download.

    pip install 'linkingmem-agent[local]'
    python examples/quickstart.py [path.lmem]
"""

import sys
import tempfile
import time
from pathlib import Path

from linkingmem_agent import Memory

path = sys.argv[1] if len(sys.argv) > 1 else str(Path(tempfile.mkdtemp()) / "quickstart.lmem")

t = time.perf_counter()
mem = Memory(path, user_id="alice")  # default: local multilingual MiniLM (384-d, en + vi + 50 languages)
print(f"opened {path} with {mem.embedder.name} in {time.perf_counter() - t:.1f}s\n")

# A few sessions of things the agent learned about Alice.
mem.remember_many(
    [
        {"text": "Alice prefers black coffee, no sugar", "entities": ["coffee"], "importance": 0.8},
        {"text": "Alice's espresso machine broke last week", "entities": ["coffee", "espresso machine"]},
        {"text": "Alice is allergic to peanuts", "entities": ["peanuts"], "importance": 1.0, "kind": "semantic"},
        {"text": "Alice is training for the Hanoi half marathon in March", "entities": ["running", "Hanoi"]},
        {"text": "Alice's dog Milo is scared of thunderstorms", "entities": ["Milo"]},
    ],
    session_id="2026-11-01",
)
dup = mem.remember("  alice prefers BLACK coffee, no sugar", session_id="2026-11-08")
print(f"duplicate merged instead of stored twice: event={dup.event!r}, id={dup.id}")

# Another user's memories never leak into Alice's recall.
mem.scoped(user_id="bob").remember("Bob loves sweet milk tea", entities=["tea"])


def show(question: str, **kw) -> None:
    print(f"\nQ: {question}")
    for m in mem.recall(question, **kw):
        tag = " (via graph)" if m.via_graph else ""
        print(f"  {m.score:.3f}  sim={m.similarity:.2f}{tag}  {m.text}")


show("What should I offer Alice to drink?", k=3)
show("Can I bake her a cake with nuts?", k=2)
show("coffee", k=3, seed_k=1, hops=1)  # leave room for graph associations

print("\nPrompt context:\n" + mem.context("plan a weekend for Alice", k=3))
print(f"\nAlice has {mem.count()} memories; Bob has {mem.count(user_id='bob')}.")
mem.close()
