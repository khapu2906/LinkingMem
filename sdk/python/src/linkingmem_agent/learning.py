"""Prompts and parsing for `Memory.learn` (LLM fact extraction + conflict resolution)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from .llms import LLM, parse_json

EXTRACT_SYSTEM = """\
You maintain the long-term memory of an AI assistant. From the conversation below, extract the \
facts worth remembering about the people in it: identity, preferences, plans, events, \
relationships, possessions, health, work, opinions, and changes to any of these.

Rules:
- Each fact is one short, self-contained sentence that makes sense alone: use names instead of \
pronouns. When the person talking to the assistant has no name, call them "User" (or the \
equivalent word in the conversation's language, e.g. "Người dùng").
- Resolve relative times ("yesterday", "next month", "last year") into absolute dates using the \
conversation date. Do not attach the conversation date to an event whose time was not stated.
- State changes explicitly ("User moved from Hanoi to Da Nang", "User no longer eats meat").
- Skip greetings, small talk, and anything said only by the assistant unless the user confirms it.
- Write each fact in the language of the conversation.
- importance: 0.0–1.0 (health, safety, identity and strong preferences are high).

Reply with JSON only:
{"facts": [{"text": "...", "entities": ["..."], "importance": 0.5}]}
If there is nothing worth remembering, reply {"facts": []}."""

RECONCILE_SYSTEM = """\
You keep an AI assistant's memory consistent. You get EXISTING memories (numbered) and NEW facts \
(lettered). Decide one action per new fact:

- "add": new information that does not repeat an existing memory. Facts that can both be true \
(likes coffee / likes tea, visited Paris / visited Rome) are both kept: add.
- "update": the new fact replaces existing memories that are no longer true or are corrected by \
it (moved city, changed job, preference reversed, plan cancelled, a more precise version of \
the same fact). List those numbers in "replaces".
- "skip": an existing memory already says the same thing. Put its number in "replaces".

Only use "update" when the old memory would now be false or redundant. When unsure, use "add".

Reply with JSON only:
{"actions": [{"fact": "A", "action": "add|update|skip", "replaces": [1]}]}"""


Action = Literal["add", "update", "skip"]


@dataclass(frozen=True)
class Fact:
    text: str
    entities: tuple[str, ...] = ()
    importance: float = 0.5


@dataclass(frozen=True)
class Decision:
    action: Action
    replaces: tuple[int, ...] = ()  # memory ids


@dataclass
class LearnResult:
    """What `Memory.learn` did."""

    #: Facts extracted by the LLM (before reconciliation).
    facts: list[Fact] = field(default_factory=list)
    #: New fact memories (``event`` = "added" or "updated").
    added: list[Any] = field(default_factory=list)
    #: Existing memories that are now superseded.
    superseded: list[Any] = field(default_factory=list)
    #: Existing memories that already said the same thing.
    skipped: list[Any] = field(default_factory=list)
    #: The raw episode memory, when ``keep_raw=True``.
    episode: Any = None


def format_content(content: str | Sequence[Mapping[str, str]], when: float | None) -> str:
    if isinstance(content, str):
        body = content
    else:
        body = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in content)
    # local time, matching how created_at timestamps are produced and displayed
    date = datetime.fromtimestamp(when).strftime("%d %B %Y") if when else None
    return (f"Conversation date: {date}\n\n" if date else "") + body


def extract_facts(llm: LLM, content: str) -> list[Fact]:
    reply = parse_json(llm.complete(EXTRACT_SYSTEM, content, max_tokens=2048))
    facts = []
    for f in reply.get("facts") or []:
        if isinstance(f, str):
            f = {"text": f}
        text = str(f.get("text", "")).strip()
        if not text:
            continue
        ents = tuple(str(e).strip() for e in f.get("entities") or [] if str(e).strip())
        try:
            imp = min(1.0, max(0.0, float(f.get("importance", 0.5))))
        except (TypeError, ValueError):
            imp = 0.5
        facts.append(Fact(text, ents, imp))
    return facts


def _letter(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def reconcile(llm: LLM, facts: Sequence[Fact], existing: Sequence[tuple[int, str]]) -> list[Decision]:
    """One LLM call deciding add / update / skip for every new fact against
    candidate existing memories ``(id, text)``. Unknown numbers are dropped, so
    a model can never touch a memory it was not shown."""
    if not existing:
        return [Decision("add") for _ in facts]
    number_to_id = {n: mid for n, (mid, _) in enumerate(existing, 1)}
    user = (
        "EXISTING:\n" + "\n".join(f"{n}. {text}" for n, (_, text) in enumerate(existing, 1))
        + "\n\nNEW:\n" + "\n".join(f"{_letter(i)}. {f.text}" for i, f in enumerate(facts))
    )
    reply = parse_json(llm.complete(RECONCILE_SYSTEM, user, max_tokens=1024))
    by_letter: dict[str, Decision] = {}
    for a in reply.get("actions") or []:
        if not isinstance(a, Mapping):
            continue
        action = str(a.get("action", "add")).lower()
        if action not in ("add", "update", "skip"):
            action = "add"
        raw = a.get("replaces") or []
        if not isinstance(raw, list):
            raw = [raw]
        ids = []
        for r in raw:
            try:
                n = int(str(r).strip().rstrip("."))
            except ValueError:
                continue
            if n in number_to_id and number_to_id[n] not in ids:
                ids.append(number_to_id[n])
        if action != "add" and not ids:
            action = "add"  # update/skip without a valid target → keep the fact
        by_letter[str(a.get("fact", "")).strip().upper()] = Decision(action, tuple(ids))  # type: ignore[arg-type]
    return [by_letter.get(_letter(i), Decision("add")) for i in range(len(facts))]
