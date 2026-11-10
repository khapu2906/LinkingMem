import array
import math
import threading

import pytest

import linkingmem as lm
from linkingmem import Filter as F

np = pytest.importorskip("numpy")


@pytest.fixture
def db(tmp_path):
    d = lm.open(tmp_path / "t.lmem")
    yield d
    d.close()


def test_version_and_repr(db):
    assert isinstance(lm.__version__, str)
    assert "open" in repr(db)


def test_props_roundtrip_all_types(db):
    props = {
        "none": None,
        "bool": True,
        "int": -7,
        "float": 3.5,
        "str": "xin chào",
        "bytes": b"\x00\xff",
        "list": [1, "a", [2.5, None]],
        "map": {"k": {"nested": False}},
    }
    with db.write() as tx:
        n = tx.insert_node("doc", props)
    with db.read() as rx:
        node = rx.get_node(n)
        assert node.props == props
        assert node["str"] == "xin chào"
        assert node.label == "doc" and node.key is None
        assert isinstance(node.props["bool"], bool)


def test_bad_props_raise_type_error(db):
    with db.write() as tx:
        with pytest.raises(TypeError):
            tx.insert_node("x", {"obj": object()})
        with pytest.raises(TypeError):
            tx.insert_node("x", {1: "non-str key"})
        tx.rollback()


def test_context_manager_commits_and_rolls_back(db):
    with db.write() as tx:
        a = tx.insert_node("n")
    with pytest.raises(RuntimeError):
        with db.write() as tx:
            tx.insert_node("n")
            raise RuntimeError("boom")
    with db.read() as rx:
        assert rx.node_count() == 1
        assert rx.get_node(a) is not None


def test_closed_transactions_raise(db):
    tx = db.write()
    tx.commit()
    with pytest.raises(lm.TransactionClosedError):
        tx.insert_node("n")
    with pytest.raises(lm.TransactionClosedError):
        tx.commit()
    rx = db.read()
    rx.close()
    with pytest.raises(lm.TransactionClosedError):
        rx.node_count()


def test_graph_api(db):
    with db.write() as tx:
        alice = tx.upsert_node("person:alice", "person", {"name": "Alice"})
        acme = tx.upsert_node("org:acme", "org", {"name": "Acme"})
        e = tx.insert_edge(alice, acme, "works_at", weight=0.8, props={"since": 2018})
        bob = tx.insert_node("person", {"name": "Bob"})
        tx.insert_edge(bob, alice, "knows")
        assert tx.upsert_node("person:alice", "person", {"name": "Alice A."}) == alice
    with db.read() as rx:
        assert rx.get_node_by_key("person:alice")["name"] == "Alice A."
        edge = rx.get_edge(e)
        assert (edge.src, edge.dst, edge.label, edge.props) == (alice, acme, "works_at", {"since": 2018})
        assert math.isclose(edge.weight, 0.8, rel_tol=1e-6)
        assert rx.neighbors(alice, "out") == [acme]
        assert rx.neighbors(alice, "in") == [bob]
        assert sorted(rx.neighbors(alice)) == sorted([acme, bob])
        assert len(rx.edges(alice)) == 2
        assert sorted(rx.nodes_by_label("person")) == sorted([alice, bob])
        visits = rx.bfs([bob], hops=2, direction="out")
        assert [v.node for v in visits] == [bob, alice, acme]
        assert visits[0].via is None and visits[2].hops == 2
        assert [v.node for v in rx.bfs([bob], hops=5, direction="out", labels=["knows"])] == [bob, alice]
        with pytest.raises(ValueError):
            rx.neighbors(alice, "sideways")
    with db.write() as tx:
        assert tx.delete_node(alice)
        assert not tx.delete_node(alice)
    with db.read() as rx:
        assert rx.edge_count() == 0


def test_errors_map_to_exception_types(db):
    with db.write() as tx:
        tx.create_space("t", 3)
        n = tx.insert_node("n")
        with pytest.raises(lm.NotFoundError):
            tx.insert_edge(n, 999, "r")
        with pytest.raises(lm.NotFoundError):
            tx.set_vector(n, "missing", [1, 2, 3])
        with pytest.raises(lm.InvalidVectorError):
            tx.set_vector(n, "t", [1, 2])
        with pytest.raises(lm.InvalidVectorError):
            tx.set_vector(n, "t", [0, 0, 0])
        with pytest.raises(lm.ConflictError):
            tx.create_space("t", 4)
        with pytest.raises(TypeError):
            tx.set_vector(n, "t", "abc")
        assert issubclass(lm.NotFoundError, lm.LinkingMemError)


def test_vectors_accept_lists_arrays_and_numpy(db):
    with db.write() as tx:
        tx.create_space("t", 4, "l2")
        a = tx.insert_node("n", vectors={"t": [1, 2, 3, 4]})
        b = tx.insert_node("n", vectors={"t": array.array("f", [0, 0, 0, 1])})
        c = tx.insert_node("n", vectors={"t": np.array([5, 5, 5, 5], dtype=np.float64)})
        d = tx.insert_node("n")
        tx.set_vector(d, "t", np.array([9, 9, 9, 9], dtype=np.float32))
    with db.read() as rx:
        assert rx.get_vector(a, "t") == [1, 2, 3, 4]
        assert rx.get_vector(c, "t") == [5, 5, 5, 5]
        hits = rx.search("t", np.zeros(4, dtype=np.float32), k=4)
        assert [h.node for h in hits] == [b, a, c, d]
        assert hits[0].distance == pytest.approx(1.0)
        (s,) = rx.spaces()
        assert (s.name, s.dim, s.metric, s.len) == ("t", 4, "l2", 4)


def test_filtered_search_with_index_and_dict_shorthand(db):
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((500, 16)).astype(np.float32)
    with db.write() as tx:
        tx.create_space("t", 16)
        tx.create_index("user")
        for i, v in enumerate(vecs):
            tx.insert_node("memory", {"user": f"u{i % 10}", "ts": i}, vectors={"t": v})
    q = rng.standard_normal(16).astype(np.float32)
    with db.read() as rx:
        assert rx.indexes() == ["user"]
        hits = rx.search("t", q, k=100, filter={"user": "u3"})
        assert len(hits) == 50
        assert all(rx.get_node(h.node)["user"] == "u3" for h in hits)
        f = F.eq("user", "u3") & F.gte("ts", 250)
        hits = rx.search("t", q, k=100, filter=f)
        assert len(hits) == 25
        assert len(rx.search("t", q, k=100, filter={"user": ["u1", "u2"]})) == 100
        assert len(rx.find_nodes(~F.eq("user", "u0") & F.lte("ts", 9))) == 9
        # exactness vs numpy brute force for the user scope
        mask = np.array([i % 10 == 3 for i in range(500)])
        sims = vecs[mask] @ q / (np.linalg.norm(vecs[mask], axis=1) * np.linalg.norm(q))
        best = np.sort(sims)[::-1][:5]
        got = [h.similarity for h in rx.search("t", q, k=5, filter={"user": "u3"})]
        np.testing.assert_allclose(got, best, rtol=1e-4)


def test_hybrid_search_and_db_shortcuts(db):
    with db.write() as tx:
        tx.create_space("t", 2)
        m1 = tx.insert_node("memory", {"user": "u1"}, vectors={"t": [1, 0]})
        tx.insert_node("memory", {"user": "u2"}, vectors={"t": [1, 0.01]})
        coffee = tx.upsert_node("entity:coffee", "entity", {"user": "u1"})
        tx.insert_edge(m1, coffee, "mentions", 0.9)
    res = db.hybrid_search("t", [1, 0], k=1, filter={"user": "u1"}, hops=1, direction="out")
    assert [r.node for r in res] == [m1, coffee]
    assert res[0].is_seed and not res[1].is_seed
    custom = db.hybrid_search("t", [1, 0], k=1, filter={"user": "u1"}, scoring=(0.0, 1.0, 0.0))
    assert custom[1].score == pytest.approx(0.9 / 2)
    assert db.search("t", [1, 0], k=1, filter={"user": "u1"})[0].node == m1
    with pytest.raises(ValueError):
        db.hybrid_search("t", [1, 0], scoring="nope")


def test_snapshot_isolation(db):
    with db.write() as tx:
        tx.create_space("t", 2, "l2")
        a = tx.insert_node("n", vectors={"t": [0, 0]})
    old = db.read()
    with db.write() as tx:
        tx.insert_node("n", vectors={"t": [0.1, 0]})
        tx.set_vector(a, "t", [9, 9])
    assert [(h.node, h.distance) for h in old.search("t", [0, 0], k=10)] == [(a, 0.0)]
    assert len(db.search("t", [0, 0], k=10)) == 2
    old.close()


def test_persistence_and_reopen(tmp_path):
    p = tmp_path / "p.lmem"
    with lm.open(p) as db:
        with db.write() as tx:
            tx.create_space("t", 3)
            n = tx.insert_node("doc", {"x": 1}, vectors={"t": [1, 2, 3]})
    with lm.open(p) as db:
        assert db.search("t", [1, 2, 3], k=1)[0].node == n
        with db.read() as rx:
            assert rx.get_node(n)["x"] == 1


def test_close_and_use_after_close(tmp_path):
    db = lm.open(tmp_path / "c.lmem")
    db.close()
    with pytest.raises(lm.LinkingMemError):
        db.read()
    assert "closed" in repr(db)


def test_threads_share_database(db):
    with db.write() as tx:
        tx.create_space("t", 8)

    def writer(t):
        for i in range(20):
            with db.write() as tx:
                tx.insert_node("n", {"t": t}, vectors={"t": np.full(8, t + i + 1, dtype=np.float32)})

    def reader():
        for _ in range(50):
            with db.read() as rx:
                n = rx.spaces()[0].len
                assert len(rx.search("t", np.ones(8), k=1000)) == n

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(3)]
    threads += [threading.Thread(target=reader) for _ in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    with db.read() as rx:
        assert rx.node_count() == 60
