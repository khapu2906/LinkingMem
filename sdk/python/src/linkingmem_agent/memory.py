"""Agent memory on top of the `linkingmem` database SDK.

Graph layout (all inside one `.lmem` file):

- ``memory`` nodes: ``text``, ``kind``, ``importance``, ``created_at``,
  ``updated_at``, ``hash``, ``metadata`` + scope props (``user_id``,
  ``agent_id``, ``session_id``); vector in space ``"text"``.
- ``entity`` nodes (unique per scope + name), linked ``memory -mentions-> entity``.
- ``session`` nodes track the last memory of a session; consecutive memories in
  a session are linked ``prev -next-> new``.
- ``learn`` (needs an LLM) stores extracted facts as ``kind="fact"`` memories.
  A fact that replaces older ones links ``new -supersedes-> old`` and marks the
  old memory ``superseded_by``; superseded memories are kept as history but
  hidden from recall / list. ``fact -derived_from-> episode`` when the raw
  content is kept.

Recall = vector search (scope-filtered) → graph expansion through shared
entities and/or session neighbours → re-rank with recency and importance.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Any, Literal

import linkingmem as lm
from linkingmem import Filter as F

from .embedders import Embedder, default_embedder, embed_query
from .learning import LearnResult, extract_facts, format_content, reconcile
from .llms import LLM

SCOPE_KEYS = ("user_id", "agent_id", "session_id")
SPACE = "text"
MEMORY, ENTITY, SESSION, CONFIG = "memory", "entity", "session", "config"
CONFIG_KEY = "__linkingmem_agent__/config"
SCHEMA_VERSION = 1
INDEXED = (*SCOPE_KEYS, "created_at", "hash", "kind")
SUPERSEDED = "superseded_by"

Event = Literal["added", "duplicate", "updated"]
#: "exact": merge only identical text (after case/whitespace/Unicode
#: normalisation) — safe default. "semantic": also merge when cosine similarity
#: ≥ ``dedup_threshold`` — embeddings cannot tell "likes" from "dislikes" or
#: "June" from "July" (bench/eval/scenarios.py), so this can drop real facts.
#: "off": always store.
Dedup = Literal["exact", "semantic", "off"]


class EmbedderMismatchError(lm.LinkingMemError):
    """The database was created with a different embedder (name or dimension)."""


@dataclass(frozen=True)
class MemoryItem:
    id: int
    text: str
    kind: str
    importance: float
    created_at: float
    updated_at: float
    metadata: dict[str, Any] = field(default_factory=dict)
    scope: dict[str, str] = field(default_factory=dict)
    #: Final recall score (relevance + recency + importance); ``None`` outside recall.
    score: float | None = None
    #: Cosine similarity to the recall query (``None`` outside recall).
    similarity: float | None = None
    #: Graph distance from the nearest direct vector match (0 = direct match).
    hops: int = 0
    #: What ``remember`` did: added a new memory or merged into a duplicate.
    event: Event | None = None
    #: Neighbouring memories of the same session (time order, excluding this
    #: one) when ``recall(window=n)`` is used.
    window: tuple[MemoryItem, ...] = ()
    #: Id of the memory that replaced this one (``learn`` conflict update).
    superseded_by: int | None = None

    @property
    def via_graph(self) -> bool:
        return self.hops > 0


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().lower()


def _hash(text: str) -> str:
    return hashlib.sha256(_normalize(text).encode()).hexdigest()[:32]


def _as_list(v: Any) -> list[float]:
    return [float(x) for x in v]


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _seconds(v: float | timedelta) -> float:
    return v.total_seconds() if isinstance(v, timedelta) else float(v)


class Memory:
    """Long-term memory for AI agents, stored in a single embedded file.

    Scope: pass ``user_id`` / ``agent_id`` / ``session_id`` to the constructor
    (defaults) or to each call (overrides). ``remember`` stores all three;
    ``recall``/``list``/``forget`` filter by ``user_id`` and ``agent_id``, and by
    ``session_id`` only when it is passed explicitly to that call — so an agent
    recalls across all of a user's sessions unless told otherwise.
    """

    def __init__(
        self,
        path: str | None = None,
        embedder: Embedder | None = None,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        dedup_threshold: float = 0.95,
        recency_half_life: float | timedelta = timedelta(days=30),
        recency_weight: float = 0.1,
        importance_weight: float = 0.1,
        extractor: Callable[[str], Iterable[str]] | None = None,
        llm: LLM | None = None,
        db: lm.Database | None = None,
        **open_options: Any,
    ) -> None:
        if (path is None) == (db is None):
            raise ValueError("pass exactly one of `path` or `db`")
        self._db = db if db is not None else lm.open(path, **open_options)
        self._owns_db = db is None
        self.embedder: Embedder = embedder if embedder is not None else default_embedder()
        self._defaults = {k: v for k, v in zip(SCOPE_KEYS, (user_id, agent_id, session_id)) if v is not None}
        self.dedup_threshold = dedup_threshold
        self.recency_half_life = _seconds(recency_half_life)
        self.recency_weight = recency_weight
        self.importance_weight = importance_weight
        self.extractor = extractor
        self.llm = llm
        self._init_schema()

    # ── lifecycle ────────────────────────────────────────────────────────────

    @property
    def db(self) -> lm.Database:
        """The underlying `linkingmem` database (for custom graph queries)."""
        return self._db

    def close(self) -> None:
        if self._owns_db:
            self._db.close()

    def __enter__(self) -> Memory:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def scoped(self, **scope: str) -> Memory:
        """A view sharing the same database with different default scope."""
        view = object.__new__(Memory)
        view.__dict__.update(self.__dict__)
        view._owns_db = False
        view._defaults = {**self._defaults, **{k: v for k, v in scope.items() if v is not None}}
        return view

    def _init_schema(self) -> None:
        name, dim = self.embedder.name, int(self.embedder.dim)
        with self._db.write() as tx:
            cfg = tx.get_node_by_key(CONFIG_KEY)
            if cfg is None:
                tx.upsert_node(CONFIG_KEY, CONFIG, {"embedder": name, "dim": dim, "schema": SCHEMA_VERSION})
            elif cfg.props.get("dim") != dim or cfg.props.get("embedder") != name:
                raise EmbedderMismatchError(
                    f"database was created with embedder {cfg.props.get('embedder')!r} "
                    f"(dim {cfg.props.get('dim')}); got {name!r} (dim {dim})"
                )
            tx.create_space(SPACE, dim, "cosine")
            for k in INDEXED:
                tx.create_index(k)

    # ── scope helpers ────────────────────────────────────────────────────────

    def _write_scope(self, overrides: Mapping[str, str | None]) -> dict[str, str]:
        s = dict(self._defaults)
        s.update({k: v for k, v in overrides.items() if v is not None})
        return s

    def _read_scope(self, overrides: Mapping[str, str | None]) -> dict[str, str]:
        s = {k: v for k, v in self._defaults.items() if k != "session_id"}
        s.update({k: v for k, v in overrides.items() if v is not None})
        return s

    @staticmethod
    def _filter(scope: Mapping[str, str], label: str = MEMORY) -> lm.Filter:
        f = F.label(label)
        for k, v in scope.items():
            f = f & F.eq(k, v)
        return f

    @staticmethod
    def _owner(scope: Mapping[str, str]) -> dict[str, str]:
        return {k: v for k, v in scope.items() if k != "session_id"}

    def _item(self, node: lm.Node, **extra: Any) -> MemoryItem:
        p = node.props
        return MemoryItem(
            id=node.id,
            text=p["text"],
            kind=p.get("kind", "episodic"),
            importance=float(p.get("importance", 0.5)),
            created_at=float(p["created_at"]),
            updated_at=float(p["updated_at"]),
            metadata=p.get("metadata") or {},
            scope={k: p[k] for k in SCOPE_KEYS if k in p},
            superseded_by=p.get(SUPERSEDED),
            **extra,
        )

    # ── write path ───────────────────────────────────────────────────────────

    def remember(
        self,
        text: str,
        *,
        kind: str = "episodic",
        importance: float = 0.5,
        metadata: Mapping[str, Any] | None = None,
        entities: Iterable[str] | None = None,
        created_at: float | None = None,
        dedup: Dedup = "exact",
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> MemoryItem:
        """Store one memory. Duplicates in the same scope are merged
        (``event == "duplicate"``) instead of stored twice — see ``Dedup``."""
        item = {"text": text, "kind": kind, "importance": importance, "metadata": metadata,
                "entities": entities, "created_at": created_at}
        return self.remember_many([item], dedup=dedup, user_id=user_id, agent_id=agent_id, session_id=session_id)[0]

    def remember_many(
        self,
        items: Iterable[str | Mapping[str, Any]],
        *,
        dedup: Dedup = "exact",
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> list[MemoryItem]:
        """Store many memories in one transaction with one embedding batch.
        Items are strings or dicts with ``text`` and optional ``kind``,
        ``importance``, ``metadata``, ``entities``, ``created_at``."""
        if dedup not in ("exact", "semantic", "off"):
            raise ValueError("dedup must be 'exact', 'semantic' or 'off'")
        semantic = dedup == "semantic"
        rows = [{"text": i} if isinstance(i, str) else dict(i) for i in items]
        for r in rows:
            if not isinstance(r.get("text"), str) or not r["text"].strip():
                raise ValueError("every memory needs non-empty `text`")
        if not rows:
            return []
        scope = self._write_scope({"user_id": user_id, "agent_id": agent_id, "session_id": session_id})
        owner = self._owner(scope)
        vectors = [_as_list(v) for v in self.embedder.embed([r["text"] for r in rows])]
        units = [_unit(v) for v in vectors]

        # Dedup against committed memories uses a snapshot taken before the
        # write; duplicates inside this batch are caught by `accepted`.
        hashes = [_hash(r["text"]) for r in rows]
        dup_of: list[int | None] = [None] * len(rows)
        if dedup != "off":
            with self._db.read() as rx:
                owner_filter = self._filter(owner)
                for i in range(len(rows)):
                    same = rx.find_nodes(owner_filter & F.eq("hash", hashes[i]))
                    if same:
                        dup_of[i] = same[0].id
                        continue
                    if semantic:
                        hit = rx.search(SPACE, vectors[i], k=1, filter=owner_filter)
                        if hit and hit[0].similarity >= self.dedup_threshold:
                            dup_of[i] = hit[0].node

        out: list[MemoryItem] = []
        accepted: list[tuple[int, list[float], str]] = []  # (node id, unit vector, hash) added in this batch
        now = time.time()
        with self._db.write() as tx:
            for i, r in enumerate(rows):
                if dedup != "off" and dup_of[i] is None:
                    for nid, u, h in accepted:
                        if h == hashes[i] or (semantic and _dot(u, units[i]) >= self.dedup_threshold):
                            dup_of[i] = nid
                            break
                names = list(r.get("entities") or (self.extractor(r["text"]) if self.extractor else []))
                target = dup_of[i]
                if target is not None and (existing := tx.get_node(target)) is not None:
                    p = existing.props
                    merged_meta = {**(p.get("metadata") or {}), **(r.get("metadata") or {})}
                    tx.merge_node_props(target, {
                        "updated_at": now,
                        "importance": max(float(p.get("importance", 0.5)), float(r.get("importance", 0.5))),
                        "metadata": merged_meta,
                    })
                    self._link_entities(tx, target, names, owner)
                    out.append(self._item(tx.get_node(target), event="duplicate"))
                    continue
                ts = float(r["created_at"]) if r.get("created_at") is not None else now
                nid = self._insert(tx, r, vectors[i], ts, names, scope)
                accepted.append((nid, units[i], hashes[i]))
                out.append(self._item(tx.get_node(nid), event="added"))
        return out

    def _insert(
        self, tx: lm.WriteTransaction, r: Mapping[str, Any], vector: list[float], ts: float,
        names: Iterable[str], scope: Mapping[str, str], chain: bool = True,
    ) -> int:
        props = {
            "text": r["text"],
            "kind": r.get("kind", "episodic"),
            "importance": float(r.get("importance", 0.5)),
            "created_at": ts,
            "updated_at": ts,
            "hash": _hash(r["text"]),
            "metadata": dict(r.get("metadata") or {}),
            **scope,
        }
        nid = tx.insert_node(MEMORY, props, vectors={SPACE: vector})
        self._link_entities(tx, nid, names, self._owner(scope))
        if chain and "session_id" in scope:
            self._chain_session(tx, nid, scope)
        return nid

    # ── learning (LLM) ───────────────────────────────────────────────────────

    def learn(
        self,
        content: str | Sequence[Mapping[str, str]],
        *,
        created_at: float | None = None,
        keep_raw: bool = False,
        candidates: int = 5,
        metadata: Mapping[str, Any] | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> LearnResult:
        """Extract facts from a message, transcript or chat (``[{"role", "content"}]``)
        with the LLM, then reconcile them with what is already known.

        Each new fact is compared with its ``candidates`` most similar active
        facts in the same scope; one LLM call decides to **add** it, **update**
        (the new fact supersedes memories that are no longer true — they stay
        as history, see ``history``) or **skip** it (already known). Two LLM
        calls per ``learn`` (one if nothing similar is stored yet). With
        ``keep_raw=True`` the content itself is also stored as an episodic
        memory linked from its facts (``derived_from``).
        """
        if self.llm is None:
            raise ValueError("learn() needs an LLM: Memory(..., llm=OpenAICompatibleLLM(...) / AnthropicLLM())")
        scope = self._write_scope({"user_id": user_id, "agent_id": agent_id, "session_id": session_id})
        owner = self._owner(scope)
        text = format_content(content, created_at)
        result = LearnResult(facts=extract_facts(self.llm, text))
        facts = result.facts
        vectors = [_as_list(v) for v in self.embedder.embed([f.text for f in facts])] if facts else []

        # candidates: active facts in scope, most similar to any new fact
        active = self._filter(owner) & F.eq("kind", "fact") & ~F.exists(SUPERSEDED)
        known: dict[int, str] = {}
        exact: dict[int, int] = {}  # fact index → existing id with identical text
        with self._db.read() as rx:
            for i, (f, v) in enumerate(zip(facts, vectors)):
                same = rx.find_nodes(active & F.eq("hash", _hash(f.text)))
                if same:
                    exact[i] = same[0].id
                    continue
                for hit in rx.search(SPACE, v, k=candidates, filter=active):
                    if hit.node not in known and (n := rx.get_node(hit.node)) is not None:
                        known[hit.node] = n.props["text"]
        todo = [i for i in range(len(facts)) if i not in exact]
        decisions = dict(zip(todo, reconcile(self.llm, [facts[i] for i in todo], list(known.items())))) if todo else {}

        ts = float(created_at) if created_at is not None else time.time()
        with self._db.write() as tx:
            episode = None
            if keep_raw:
                raw = {"text": format_content(content, None), "metadata": dict(metadata or {})}
                episode = self._insert(tx, raw, _as_list(self.embedder.embed([raw["text"]])[0]), ts, [], scope)
                result.episode = self._item(tx.get_node(episode))
            for i, f in enumerate(facts):
                if i in exact:
                    decision_targets, action = (exact[i],), "skip"
                else:
                    d = decisions[i]
                    decision_targets, action = d.replaces, d.action
                if action == "skip":
                    for t in decision_targets:
                        if tx.get_node(t) is not None:
                            tx.merge_node_props(t, {"updated_at": time.time()})
                            result.skipped.append(self._item(tx.get_node(t)))
                    continue
                row = {"text": f.text, "kind": "fact", "importance": f.importance, "metadata": dict(metadata or {})}
                # facts are not chained into the session timeline (that is for raw turns)
                nid = self._insert(tx, row, vectors[i], ts, f.entities, scope, chain=False)
                if episode is not None:
                    tx.insert_edge(nid, episode, "derived_from", 1.0)
                event = "added"
                for t in decision_targets if action == "update" else ():
                    old = tx.get_node(t)
                    if old is None or old.label != MEMORY or old.props.get(SUPERSEDED) is not None:
                        continue
                    tx.merge_node_props(t, {SUPERSEDED: nid, "valid_to": ts})
                    tx.insert_edge(nid, t, "supersedes", 1.0)
                    result.superseded.append(self._item(tx.get_node(t)))
                    event = "updated"
                result.added.append(self._item(tx.get_node(nid), event=event))
        return result

    def history(self, id: int) -> list[MemoryItem]:
        """Versions of a fact, oldest first: the memories it (transitively)
        superseded, itself, and whatever superseded it since."""
        with self._db.read() as rx:
            node = rx.get_node(id)
            if node is None or node.label != MEMORY:
                raise lm.NotFoundError(f"memory {id} not found")
            older, frontier, seen = [], [id], {id}
            while frontier:
                cur = frontier.pop()
                for e in rx.edges(cur, "out"):
                    if e.label == "supersedes" and e.dst not in seen and (n := rx.get_node(e.dst)) is not None:
                        seen.add(e.dst)
                        older.append(self._item(n))
                        frontier.append(e.dst)
            newer, cur = [], node
            while (nxt := cur.props.get(SUPERSEDED)) is not None and nxt not in seen:
                n = rx.get_node(nxt)
                if n is None:
                    break
                seen.add(nxt)
                newer.append(self._item(n))
                cur = n
        older.sort(key=lambda m: (m.created_at, m.id))
        return [*older, self._item(node), *newer]

    @staticmethod
    def _entity_key(owner: Mapping[str, str], name: str) -> str:
        return "entity:" + "|".join(f"{k}={owner[k]}" for k in sorted(owner)) + ":" + _normalize(name)

    def _link_entities(self, tx: lm.WriteTransaction, nid: int, names: Iterable[str], owner: Mapping[str, str]) -> None:
        linked = set(tx.neighbors(nid, "out"))
        for name in names:
            if not name or not name.strip():
                continue
            key = self._entity_key(owner, name)
            ent = tx.get_node_by_key(key)
            eid = ent.id if ent else tx.upsert_node(key, ENTITY, {"name": name.strip(), **owner})
            if eid not in linked:
                tx.insert_edge(nid, eid, "mentions", 1.0)
                linked.add(eid)

    @staticmethod
    def _session_key(scope: Mapping[str, str]) -> str:
        return "session:" + "|".join(f"{k}={scope[k]}" for k in sorted(scope))

    def _chain_session(self, tx: lm.WriteTransaction, nid: int, scope: Mapping[str, str]) -> None:
        key = self._session_key(scope)
        s = tx.get_node_by_key(key)
        if s is None:
            tx.upsert_node(key, SESSION, {**scope, "last": nid})
            return
        prev = s.props.get("last")
        if prev is not None and tx.get_node(prev) is not None:
            tx.insert_edge(prev, nid, "next", 1.0)
        tx.merge_node_props(s.id, {"last": nid})

    def update(
        self,
        id: int,
        *,
        text: str | None = None,
        importance: float | None = None,
        kind: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryItem:
        """Edit a memory in place (re-embeds when ``text`` changes)."""
        vec = _as_list(self.embedder.embed([text])[0]) if text is not None else None
        with self._db.write() as tx:
            node = tx.get_node(id)
            if node is None or node.label != MEMORY:
                raise lm.NotFoundError(f"memory {id} not found")
            patch: dict[str, Any] = {"updated_at": time.time()}
            if text is not None:
                patch.update(text=text, hash=_hash(text))
                tx.set_vector(id, SPACE, vec)
            if importance is not None:
                patch["importance"] = float(importance)
            if kind is not None:
                patch["kind"] = kind
            if metadata is not None:
                patch["metadata"] = {**(node.props.get("metadata") or {}), **metadata}
            tx.merge_node_props(id, patch)
            return self._item(tx.get_node(id), event="updated")

    # ── read path ────────────────────────────────────────────────────────────

    def recall(
        self,
        query: str,
        *,
        k: int = 5,
        hops: int = 1,
        seed_k: int | None = None,
        expand: Sequence[Literal["entities", "session"]] = ("entities",),
        kinds: Sequence[str] | None = None,
        where: lm.Filter | Mapping[str, Any] | None = None,
        min_score: float | None = None,
        scoring: str | tuple[float, float, float] = "balanced",
        window: int = 0,
        include_superseded: bool = False,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> list[MemoryItem]:
        """Most relevant memories for ``query``.

        Memories superseded by ``learn`` are hidden unless ``include_superseded``.

        ``window=n`` attaches up to ``n`` memories before and after each result
        from the same session (``item.window``) — extra context around a hit
        that does not compete for the ``k`` result slots.

        ``seed_k`` direct vector matches (default ``k``) are expanded ``hops``
        memory-to-memory steps (0 = pure vector search) along the link types in
        ``expand``: ``"entities"`` (memories sharing an entity) and/or
        ``"session"`` (neighbouring memories in the same session). The best
        ``k`` of seeds + associated memories are returned; use ``seed_k < k`` to
        leave room for associations. Final score =
        hybrid relevance + ``recency_weight``·recency + ``importance_weight``·importance,
        where recency halves every ``recency_half_life``.
        """
        scope = self._read_scope({"user_id": user_id, "agent_id": agent_id, "session_id": session_id})
        f = self._filter(scope)
        if not include_superseded:
            f = f & ~F.exists(SUPERSEDED)
        if kinds:
            f = f & F.is_in("kind", list(kinds))
        if where is not None:
            f = f & (where if isinstance(where, lm.Filter) else self._filter_from_dict(where))
        q = _as_list(embed_query(self.embedder, [query])[0])
        now = time.time()
        # (edge labels, graph hops, graph hops per memory hop) per expansion type
        plans = []
        if hops > 0:
            for e in dict.fromkeys(expand):
                if e == "entities":
                    plans.append((["mentions"], 2 * hops, 2))   # memory → entity → memory
                elif e == "session":
                    plans.append((["next"], hops, 1))           # memory → memory
                else:
                    raise ValueError(f"unknown expansion {e!r} (use 'entities' / 'session')")
        if not plans:
            plans.append((["mentions"], 0, 1))
        with self._db.read() as rx:
            best: dict[int, tuple[float, float, int]] = {}  # node → (score, similarity, memory hops)
            for labels, graph_hops, per_hop in plans:
                for r in rx.hybrid_search(
                    SPACE, q, k=seed_k or k, filter=f, hops=graph_hops, labels=labels,
                    max_nodes=max(50, 20 * k), scoring=scoring, limit=4 * k,
                ):
                    cand = (r.score, r.similarity, r.hops // per_hop)
                    if r.node not in best or cand[0] > best[r.node][0]:
                        best[r.node] = cand
            out = []
            for nid, (base, sim, mem_hops) in best.items():
                node = rx.get_node(nid)
                if node is None:
                    continue
                age = max(0.0, now - float(node.props["created_at"]))
                recency = 0.5 ** (age / self.recency_half_life) if self.recency_half_life > 0 else 0.0
                importance = float(node.props.get("importance", 0.5))
                score = base + self.recency_weight * recency + self.importance_weight * importance
                if min_score is not None and score < min_score:
                    continue
                out.append(self._item(node, score=score, similarity=sim, hops=mem_hops))
            out.sort(key=lambda m: m.score, reverse=True)
            out = out[:k]
            if window > 0:
                out = [replace(m, window=self._window(rx, m.id, window)) for m in out]
        return out

    def _window(self, rx: lm.ReadTransaction, nid: int, n: int) -> tuple[MemoryItem, ...]:
        def walk(start: int, direction: str) -> list[MemoryItem]:
            found, cur = [], start
            for _ in range(n):
                nxt = [e for e in rx.edges(cur, direction) if e.label == "next"]
                if not nxt:
                    break
                cur = nxt[0].src if direction == "in" else nxt[0].dst
                node = rx.get_node(cur)
                if node is None or node.label != MEMORY:
                    break
                found.append(self._item(node))
            return found

        return (*reversed(walk(nid, "in")), *walk(nid, "out"))

    def context(self, query: str, *, k: int = 5, max_chars: int | None = 2000, **kwargs: Any) -> str:
        """Recalled memories formatted as a bullet list for an LLM prompt.

        With ``window=n`` each hit is shown inside its surrounding session
        excerpt; overlapping excerpts are merged and kept in time order.
        """
        results = self.recall(query, k=k, **kwargs)
        if not any(m.window for m in results):
            blocks = [[m] for m in results]
        else:
            # merge overlapping windows, rank blocks by their best hit
            blocks, seen = [], {}
            for m in results:
                ids = [x.id for x in m.window] + [m.id]
                hit = next((seen[i] for i in ids if i in seen), None)
                members = {x.id: x for x in (*m.window, m)}
                if hit is None:
                    blocks.append(members)
                    hit = len(blocks) - 1
                else:
                    blocks[hit].update(members)
                for i in members:
                    seen[i] = hit
            blocks = [sorted(b.values(), key=lambda x: (x.created_at, x.id)) for b in blocks]
        lines, total = [], 0
        for block in blocks:
            text = "\n".join(f"- {m.text}" for m in block)
            if max_chars is not None and total + len(text) > max_chars:
                break
            lines.append(text)
            total += len(text) + 1
        return "\n".join(lines) if all(len(b) == 1 for b in blocks) else "\n---\n".join(lines)

    @staticmethod
    def _filter_from_dict(d: Mapping[str, Any]) -> lm.Filter:
        f: lm.Filter | None = None
        for k, v in d.items():
            part = F.is_in(k, list(v)) if isinstance(v, (list, tuple)) else F.eq(k, v)
            f = part if f is None else f & part
        if f is None:
            raise ValueError("empty `where`")
        return f

    def get(self, id: int) -> MemoryItem | None:
        with self._db.read() as rx:
            node = rx.get_node(id)
        return self._item(node) if node is not None and node.label == MEMORY else None

    def list(
        self,
        *,
        limit: int | None = None,
        kinds: Sequence[str] | None = None,
        newest_first: bool = True,
        include_superseded: bool = False,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> list[MemoryItem]:
        scope = self._read_scope({"user_id": user_id, "agent_id": agent_id, "session_id": session_id})
        f = self._filter(scope)
        if not include_superseded:
            f = f & ~F.exists(SUPERSEDED)
        if kinds:
            f = f & F.is_in("kind", list(kinds))
        with self._db.read() as rx:
            items = [self._item(n) for n in rx.find_nodes(f)]
        items.sort(key=lambda m: (m.created_at, m.id), reverse=newest_first)
        return items[:limit] if limit is not None else items

    def count(self, *, user_id: str | None = None, agent_id: str | None = None, session_id: str | None = None) -> int:
        return len(self.list(user_id=user_id, agent_id=agent_id, session_id=session_id))

    # ── forgetting ───────────────────────────────────────────────────────────

    def forget(
        self,
        id: int | None = None,
        *,
        older_than: float | timedelta | None = None,
        before: float | None = None,
        where: lm.Filter | Mapping[str, Any] | None = None,
        all: bool = False,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Delete one memory by id, or every memory in scope matching the given
        criteria (``older_than`` seconds/timedelta, ``before`` timestamp,
        ``where`` filter). Deleting a whole scope requires ``all=True``.
        Returns the number of memories deleted."""
        with self._db.write() as tx:
            if id is not None:
                node = tx.get_node(id)
                if node is None or node.label != MEMORY:
                    return 0
                return self._delete(tx, [id])
            if older_than is None and before is None and where is None and not all:
                raise ValueError("refusing to forget a whole scope without all=True")
            scope = self._read_scope({"user_id": user_id, "agent_id": agent_id, "session_id": session_id})
            f = self._filter(scope)
            cutoff = None
            if older_than is not None:
                cutoff = time.time() - _seconds(older_than)
            if before is not None:
                cutoff = before if cutoff is None else min(cutoff, before)
            if cutoff is not None:
                f = f & F.lte("created_at", cutoff)
            if where is not None:
                f = f & (where if isinstance(where, lm.Filter) else self._filter_from_dict(where))
            return self._delete(tx, [n.id for n in tx.find_nodes(f)])

    def clear(self, *, user_id: str | None = None, agent_id: str | None = None, session_id: str | None = None) -> int:
        """Delete every memory in scope."""
        return self.forget(all=True, user_id=user_id, agent_id=agent_id, session_id=session_id)

    def _delete(self, tx: lm.WriteTransaction, ids: Sequence[int]) -> int:
        touched_entities: set[int] = set()
        for nid in ids:
            edges = tx.edges(nid, "both")
            prevs = [e.src for e in edges if e.label == "next" and e.dst == nid]
            nexts = [e.dst for e in edges if e.label == "next" and e.src == nid]
            touched_entities.update(e.dst for e in edges if e.label == "mentions" and e.src == nid)
            restore = [e.dst for e in edges if e.label == "supersedes" and e.src == nid]
            node = tx.get_node(nid)
            tx.delete_node(nid)
            # deleting a newer version brings back the versions it replaced
            for old_id in restore:
                old = tx.get_node(old_id)
                if old is not None and old.props.get(SUPERSEDED) == nid:
                    tx.set_node_props(old_id, {k: v for k, v in old.props.items() if k not in (SUPERSEDED, "valid_to")})
            # keep the session chain connected: prev -next-> next
            for p in prevs:
                for n in nexts:
                    tx.insert_edge(p, n, "next", 1.0)
            # move the session's "last" pointer back if needed
            if node is not None and "session_id" in node.props:
                scope = {k: node.props[k] for k in SCOPE_KEYS if k in node.props}
                s = tx.get_node_by_key(self._session_key(scope))
                if s is not None and s.props.get("last") == nid:
                    tx.merge_node_props(s.id, {"last": prevs[0] if prevs else None})
        for eid in touched_entities:
            if tx.get_node(eid) is not None and not tx.neighbors(eid, "both"):
                tx.delete_node(eid)
        return len(ids)
