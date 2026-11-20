"""`Memory.learn` with a scripted LLM (no network)."""

import json
import re

import pytest

from linkingmem_agent import FunctionLLM, Memory
from linkingmem_agent.learning import EXTRACT_SYSTEM, RECONCILE_SYSTEM, reconcile
from linkingmem_agent.llms import parse_json

from test_agent import EMB


class ScriptedLLM:
    """Extraction: one fact per line of the content (after the date header).
    Reconciliation: `rules` maps a new-fact substring to (action, existing-text substring)."""

    def __init__(self, rules=None):
        self.rules = rules or {}
        self.calls = []

    def __call__(self, system, user):
        self.calls.append(system)
        if system == EXTRACT_SYSTEM:
            lines = [l for l in user.splitlines() if l.strip() and not l.startswith("Conversation date:")]
            facts = [{"text": re.sub(r"^\w+: ", "", l), "entities": [], "importance": 0.6} for l in lines]
            return "```json\n" + json.dumps({"facts": facts}) + "\n```"
        assert system == RECONCILE_SYSTEM
        existing = dict(re.findall(r"^(\d+)\. (.*)$", user.split("NEW:")[0], re.M))
        new = re.findall(r"^([A-Z]+)\. (.*)$", user.split("NEW:")[1], re.M)
        actions = []
        for letter, text in new:
            act = {"fact": letter, "action": "add"}
            for needle, (action, old) in self.rules.items():
                if needle in text:
                    nums = [int(n) for n, t in existing.items() if old in t]
                    act = {"fact": letter, "action": action, "replaces": nums}
            actions.append(act)
        return "Sure! " + json.dumps({"actions": actions})


@pytest.fixture
def make(tmp_path):
    mems = []

    def _make(llm):
        m = Memory(str(tmp_path / f"m{len(mems)}.lmem"), EMB, user_id="u1", llm=FunctionLLM(llm))
        mems.append(m)
        return m

    yield _make
    for m in mems:
        m.close()


def test_learn_requires_llm(tmp_path):
    with Memory(str(tmp_path / "x.lmem"), EMB, user_id="u1") as m, pytest.raises(ValueError, match="LLM"):
        m.learn("User lives in Hanoi")


def test_learn_adds_facts_and_first_call_skips_reconcile(make):
    llm = ScriptedLLM()
    mem = make(llm)
    r = mem.learn("User lives in Hanoi\nUser has a cat named Miso")
    assert [f.text for f in r.facts] == ["User lives in Hanoi", "User has a cat named Miso"]
    assert [m.event for m in r.added] == ["added", "added"]
    assert all(m.kind == "fact" for m in r.added)
    assert llm.calls == [EXTRACT_SYSTEM]  # nothing stored yet → no reconcile call
    assert mem.count() == 2


def test_update_supersedes_and_hides_old_fact(make):
    llm = ScriptedLLM({"moved to Da Nang": ("update", "lives in Hanoi")})
    mem = make(llm)
    old = mem.learn("User lives in Hanoi", created_at=1_700_000_000).added[0]
    r = mem.learn("User moved to Da Nang", created_at=1_710_000_000)
    new = r.added[0]
    assert new.event == "updated"
    assert [m.id for m in r.superseded] == [old.id]

    hits = mem.recall("where does the user live, Hanoi or Da Nang?", k=5)
    assert [h.text for h in hits] == ["User moved to Da Nang"]
    assert old.id not in {m.id for m in mem.list()}
    assert old.id in {m.id for m in mem.list(include_superseded=True)}
    assert old.id in {h.id for h in mem.recall("user lives in Hanoi", k=5, include_superseded=True)}

    stale = mem.get(old.id)
    assert stale.superseded_by == new.id
    assert [m.text for m in mem.history(new.id)] == ["User lives in Hanoi", "User moved to Da Nang"]
    assert [m.id for m in mem.history(old.id)] == [old.id, new.id]


def test_deleting_newer_version_restores_old(make):
    mem = make(ScriptedLLM({"moved to Da Nang": ("update", "lives in Hanoi")}))
    old = mem.learn("User lives in Hanoi").added[0]
    new = mem.learn("User moved to Da Nang").added[0]
    assert mem.forget(new.id) == 1
    assert mem.get(old.id).superseded_by is None
    assert [m.id for m in mem.list()] == [old.id]


def test_skip_and_exact_duplicates(make):
    llm = ScriptedLLM({"enjoys black coffee": ("skip", "black coffee")})
    mem = make(llm)
    first = mem.learn("User drinks black coffee").added[0]
    r = mem.learn("User enjoys black coffee")
    assert r.added == [] and [m.id for m in r.skipped] == [first.id]
    n_calls = len(llm.calls)
    r = mem.learn("user drinks  black coffee")  # identical after normalisation: no reconcile call
    assert [m.id for m in r.skipped] == [first.id]
    assert len(llm.calls) == n_calls + 1
    assert mem.count() == 1


def test_compatible_facts_both_kept(make):
    mem = make(ScriptedLLM())
    mem.learn("User likes coffee")
    mem.learn("User likes tea")
    assert sorted(m.text for m in mem.list()) == ["User likes coffee", "User likes tea"]


def test_keep_raw_links_episode_and_chat_input(make):
    mem = make(ScriptedLLM())
    chat = [{"role": "user", "content": "User adopted a dog named Bo"}]
    r = mem.learn(chat, keep_raw=True, session_id="s1", created_at=1_700_000_000)
    assert r.episode is not None and r.episode.kind == "episodic"
    assert r.episode.text == "user: User adopted a dog named Bo"
    fact = r.added[0]
    assert fact.scope["session_id"] == "s1" and fact.created_at == 1_700_000_000
    with mem.db.read() as rx:
        assert [(e.label, e.dst) for e in rx.edges(fact.id, "out") if e.label == "derived_from"] == [
            ("derived_from", r.episode.id)
        ]
        # facts stay out of the session timeline
        assert not [e for e in rx.edges(fact.id, "both") if e.label == "next"]


def test_scope_isolation(make):
    mem = make(ScriptedLLM({"moved": ("update", "lives in")}))
    mem.learn("User lives in Hanoi", user_id="alice")
    r = mem.learn("User moved to Hue", user_id="bob")
    assert r.superseded == []  # alice's fact was never a candidate
    assert [m.text for m in mem.list(user_id="alice")] == ["User lives in Hanoi"]


def test_reconcile_ignores_unknown_numbers_and_bad_actions():
    reply = json.dumps({"actions": [
        {"fact": "A", "action": "update", "replaces": [7]},       # unknown → add
        {"fact": "B", "action": "explode"},                         # invalid → add
        {"fact": "C", "action": "skip", "replaces": ["1."]},       # tolerant parse
    ]})
    facts = [type("F", (), {"text": t})() for t in "abc"]
    out = reconcile(FunctionLLM(lambda s, u: reply), facts, [(42, "old")])
    assert [(d.action, d.replaces) for d in out] == [("add", ()), ("add", ()), ("skip", (42,))]


def test_parse_json_variants():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('```json\n{"a": "}"}\n```') == {"a": "}"}
    assert parse_json('Here you go: {"a": {"b": 2}} hope it helps') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        parse_json("no json here")
