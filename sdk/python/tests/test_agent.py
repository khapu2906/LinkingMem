import hashlib
import math
import re
import time
from datetime import timedelta

import pytest

import linkingmem as lm
from linkingmem_agent import EmbedderMismatchError, FunctionEmbedder, Memory

DIM = 256


def bow(texts):
    """Deterministic bag-of-words embedding: shared words → similar vectors."""
    out = []
    for t in texts:
        v = [0.0] * DIM
        for w in re.findall(r"\w+", t.lower()):
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % DIM] += 1.0 if (h >> 8) & 1 else -1.0
        if not any(v):
            v[0] = 1.0
        out.append(v)
    return out


EMB = FunctionEmbedder(bow, DIM, name="test-bow")


@pytest.fixture
def mem(tmp_path):
    m = Memory(str(tmp_path / "m.lmem"), EMB, user_id="u1")
    yield m
    m.close()


def test_remember_get_and_scope(mem):
    a = mem.remember("User prefers black coffee", importance=0.8, metadata={"src": "chat"}, session_id="s1")
    assert a.event == "added"
    got = mem.get(a.id)
    assert got.text == "User prefers black coffee"
    assert got.importance == pytest.approx(0.8)
    assert got.metadata == {"src": "chat"}
    assert got.scope == {"user_id": "u1", "session_id": "s1"}
    assert mem.count() == 1


def test_recall_ranks_relevant_first_and_isolates_users(mem):
    mem.remember_many([
        "User prefers black coffee in the morning",
        "User's dog is called Milo",
        "User works as a nurse on night shifts",
    ])
    other = mem.scoped(user_id="u2")
    other.remember("Another user also loves black coffee")
    res = mem.recall("what coffee does the user drink", k=3, hops=0)
    assert res[0].text.startswith("User prefers black coffee")
    assert all(r.scope["user_id"] == "u1" for r in res)
    assert [r.text for r in other.recall("coffee", k=5)] == ["Another user also loves black coffee"]
    assert res[0].similarity is not None and res[0].score >= res[-1].score


def test_dedup_exact_semantic_and_batch(mem):
    a = mem.remember("User prefers black coffee", importance=0.3)
    b = mem.remember("  user PREFERS black   coffee ", importance=0.9, metadata={"k": 1})
    assert b.event == "duplicate" and b.id == a.id
    assert b.importance == pytest.approx(0.9) and b.metadata == {"k": 1}
    # default "exact": same meaning but different text is kept (no silent data loss)
    c = mem.remember("black coffee user prefers")  # same words → cosine 1.0
    assert c.event == "added" and mem.count() == 2
    mem.forget(c.id)
    # opt-in "semantic" merges it
    c = mem.remember("black coffee user prefers", dedup="semantic")
    assert c.event == "duplicate" and c.id == a.id
    assert mem.count() == 1
    d = mem.remember("User prefers black coffee", dedup="off")
    assert d.event == "added" and mem.count() == 2
    with pytest.raises(ValueError):
        mem.remember("x", dedup=True)

    batch = mem.remember_many(["Milo is the dog", "the dog is Milo", "Milo likes walks", "MILO is the dog"])
    assert [x.event for x in batch] == ["added", "added", "added", "duplicate"]
    assert batch[3].id == batch[0].id
    sem = mem.remember_many(["Bo is the cat", "the cat is Bo"], dedup="semantic")
    assert [x.event for x in sem] == ["added", "duplicate"]


def test_dedup_is_per_scope(mem):
    mem.remember("User prefers black coffee")
    other = mem.remember("User prefers black coffee", user_id="u2")
    assert other.event == "added"


def test_entities_link_related_memories(mem):
    a = mem.remember("I bought a new espresso machine", entities=["espresso machine", "coffee"])
    b = mem.remember("Milo knocked over the grinder", entities=["coffee"])
    mem.remember("Unrelated note about taxes")
    direct = mem.recall("new espresso machine bought", k=5, seed_k=1, hops=0)
    assert [m.id for m in direct] == [a.id]
    linked = mem.recall("new espresso machine bought", k=5, seed_k=1, hops=1)
    assert [m.id for m in linked] == [a.id, b.id]
    assert not linked[0].via_graph and linked[1].via_graph and linked[1].hops == 1


def test_entities_do_not_bridge_scopes(mem):
    mem.remember("I bought a new espresso machine", entities=["coffee"])
    secret = mem.remember("u2 secret coffee note", entities=["coffee"], user_id="u2")
    res = mem.recall("espresso machine", k=10, seed_k=1, hops=2)
    assert secret.id not in [m.id for m in res]
    # the same entity name in another scope is a different entity node
    with mem.db.read() as rx:
        assert len(rx.nodes_by_label("entity")) == 2
    assert [m.id for m in mem.recall("coffee note", k=10, user_id="u2")] == [secret.id]


def test_extractor_function(tmp_path):
    m = Memory(str(tmp_path / "x.lmem"), EMB, user_id="u1",
               extractor=lambda t: [w for w in re.findall(r"[A-Z]\w+", t)])
    a = m.remember("Alice met Bob in Hanoi")
    b = m.remember("weather report mentions Hanoi rain")
    res = m.recall("Alice met Bob", k=5, seed_k=1, hops=1)
    assert [x.id for x in res] == [a.id, b.id] and res[1].via_graph
    m.close()


def test_session_chain_and_explicit_session_filter(mem):
    s1 = [mem.remember(t, session_id="s1") for t in ["first message alpha", "second message beta", "third message gamma"]]
    mem.remember("other session delta", session_id="s2")
    assert "other session delta" in {m.text for m in mem.recall("session delta", k=10, hops=0)}
    only_s1 = mem.recall("message session", k=10, hops=0, session_id="s1")
    assert {m.id for m in only_s1} <= {m.id for m in s1}
    with mem.db.read() as rx:
        assert rx.neighbors(s1[0].id, "out") == [s1[1].id]
        assert rx.neighbors(s1[1].id, "out") == [s1[2].id]
    # forgetting the middle keeps the chain connected
    assert mem.forget(s1[1].id) == 1
    with mem.db.read() as rx:
        assert rx.neighbors(s1[0].id, "out") == [s1[2].id]
    # forgetting the last moves the session pointer back
    mem.forget(s1[2].id)
    nxt = mem.remember("fourth message epsilon", session_id="s1")
    with mem.db.read() as rx:
        assert rx.neighbors(s1[0].id, "out") == [nxt.id]


def test_forget_variants_and_orphan_entities(mem):
    now = time.time()
    old = mem.remember("ancient memory one", created_at=now - 100 * 86400, entities=["history"])
    mid = mem.remember("older memory two", created_at=now - 10 * 86400, kind="semantic")
    new = mem.remember("fresh memory three")
    with pytest.raises(ValueError):
        mem.forget()
    assert mem.forget(older_than=timedelta(days=30)) == 1
    assert mem.get(old.id) is None
    with mem.db.read() as rx:
        assert rx.find_nodes(lm.Filter.label("entity")) == []  # orphan pruned
    assert mem.forget(where={"kind": "semantic"}) == 1
    assert mem.get(mid.id) is None
    assert mem.forget(999_999) == 0
    mem.remember("someone else", user_id="u2")
    assert mem.clear() == 1
    assert mem.get(new.id) is None
    assert mem.count(user_id="u2") == 1


def test_update_reembeds(mem):
    a = mem.remember("User lives in Hanoi")
    mem.remember("User likes hiking")
    upd = mem.update(a.id, text="User moved to Saigon", importance=0.9, metadata={"v": 2})
    assert upd.event == "updated" and upd.text == "User moved to Saigon"
    assert mem.recall("moved to Saigon", k=1, hops=0)[0].id == a.id
    with pytest.raises(lm.NotFoundError):
        mem.update(424242, text="x")


def test_kinds_list_and_context(mem):
    mem.remember("fact one about tea", kind="semantic")
    mem.remember("event two about tea", kind="episodic")
    assert [m.kind for m in mem.recall("tea", kinds=["semantic"], hops=0)] == ["semantic"]
    items = mem.list()
    assert [m.text for m in items] == ["event two about tea", "fact one about tea"]
    assert len(mem.list(limit=1)) == 1
    ctx = mem.context("tea", k=2)
    assert ctx.startswith("- ") and "tea" in ctx
    assert mem.context("tea", k=2, max_chars=5) == ""


def test_recency_breaks_ties(mem):
    now = time.time()
    old = mem.remember("meeting notes project apollo", created_at=now - 365 * 86400, dedup="off")
    new = mem.remember("meeting notes project apollo", created_at=now, dedup="off")
    res = mem.recall("meeting notes project apollo", k=2, hops=0)
    assert [r.id for r in res] == [new.id, old.id]


def test_persistence_and_embedder_mismatch(tmp_path):
    p = str(tmp_path / "p.lmem")
    with Memory(p, EMB, user_id="u1") as m:
        a = m.remember("persist me please")
    with Memory(p, EMB, user_id="u1") as m:
        assert m.recall("persist me", k=1)[0].id == a.id
    with pytest.raises(EmbedderMismatchError):
        Memory(p, FunctionEmbedder(lambda ts: [[1.0] * 8 for _ in ts], 8, name="other"))


def test_shared_db_and_validation(tmp_path):
    db = lm.open(tmp_path / "shared.lmem")
    m = Memory(db=db, embedder=EMB)
    m.remember("global memory without scope")
    with db.read() as rx:
        assert len(rx.nodes_by_label("memory")) == 1
    m.close()  # does not close a db it does not own
    db.read().close()
    with pytest.raises(ValueError):
        Memory(embedder=EMB)
    with pytest.raises(ValueError):
        m.remember("   ")
    db.close()


def test_session_expansion_finds_neighbouring_turns(mem):
    turns = ["we adopted a puppy yesterday", "what breed is it", "a golden retriever named Bo",
             "unrelated chat about taxes", "more unrelated chat about weather"]
    items = mem.remember_many(turns, session_id="s1")
    vec = mem.recall("adopted a puppy", k=3, seed_k=1, hops=0)
    assert [m.id for m in vec] == [items[0].id]
    sess = mem.recall("adopted a puppy", k=3, seed_k=1, hops=1, expand=["session"])
    assert [m.id for m in sess] == [items[0].id, items[1].id]
    assert sess[1].hops == 1 and sess[1].via_graph
    two = mem.recall("adopted a puppy", k=3, seed_k=1, hops=2, expand=["session"])
    assert {m.id for m in two} == {items[0].id, items[1].id, items[2].id}
    assert max(m.hops for m in two) == 2
    with pytest.raises(ValueError):
        mem.recall("x", expand=["nope"])


def test_window_attaches_session_neighbours(mem):
    turns = ["we adopted a puppy yesterday", "what breed is it", "a golden retriever named Bo",
             "unrelated chat about taxes"]
    items = mem.remember_many(turns, session_id="s1")
    other = mem.remember("puppy training classes start monday", session_id="s2")
    res = mem.recall("adopted a puppy", k=1, hops=0, window=1)
    assert res[0].id == items[0].id
    assert [w.id for w in res[0].window] == [items[1].id]
    mid = mem.recall("what breed is it", k=1, hops=0, window=1)[0]
    assert [w.id for w in mid.window] == [items[0].id, items[2].id]
    assert mem.recall("adopted a puppy", k=1, hops=0)[0].window == ()
    ctx = mem.context("adopted puppy", k=2, hops=0, window=1)  # hits: turn 0 (s1) + other (s2)
    blocks = ctx.split("\n---\n")
    assert len(blocks) == 2, ctx                      # one excerpt per session
    assert blocks[0].splitlines() == [f"- {turns[0]}", f"- {turns[1]}"]  # time order
    assert blocks[1] == f"- {other.text}"
    lines = [l for l in mem.context("adopted puppy breed", k=2, hops=0, window=1).splitlines() if l.startswith("- ")]
    assert len(lines) == len(set(lines)), "overlapping windows merged, no duplicates"
