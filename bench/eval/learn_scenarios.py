#!/usr/bin/env python3
"""Tier-B scenarios for `Memory.learn` (Phase 5): LLM fact extraction + conflict update.

Uses the same golden set as scenarios.py (`scenarios/v1.json`), per language:

- knowledge updates (n=6): learn(old) then learn(new). Pass = the old fact is
  superseded and recall's top-1 is a fact learned from the new statement.
  (The Phase 4 baseline, recency re-ranking only, ranks the new fact first in
  0.50 en / 0.83 vi.)
- false supersedes: learn the 20 independent bank facts one by one; none
  should supersede another.
- same-meaning pairs (n=5): the second statement should be skipped (no
  duplicate fact).
- different-meaning pairs (n=5, e.g. likes / dislikes, June / July): the second
  statement must stay recallable as an active fact (skipping it = data loss).

    export LINKINGMEM_EVAL_BASE_URL=https://…/v1 LINKINGMEM_EVAL_API_KEY=…
    sdk/python/.venv/bin/python -I bench/eval/learn_scenarios.py --model <id> --rpm 10

LLM responses are cached in bench/eval/results/learn_cache.jsonl (git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

from linkingmem_agent import Memory, OpenAICompatibleLLM, SentenceTransformerEmbedder

HERE = Path(__file__).resolve().parent
LANGS = ("en", "vi")
DAY = 86400.0


class CachedLLM:
    """Disk cache + requests-per-minute throttle around any LLM."""

    def __init__(self, inner, cache_path: Path, rpm: float):
        self.inner, self.cache_path = inner, cache_path
        self.cache = {}
        if cache_path.exists():
            for line in cache_path.read_text().splitlines():
                rec = json.loads(line)
                self.cache[rec["key"]] = rec["reply"]
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self.next_slot = 0.0
        self.lock = threading.Lock()
        self.calls = self.cached = 0

    @property
    def name(self) -> str:
        return self.inner.name

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> str:
        key = hashlib.sha256(json.dumps([self.inner.name, system, user, max_tokens]).encode()).hexdigest()
        if key in self.cache:
            self.cached += 1
            return self.cache[key]
        with self.lock:
            now = time.monotonic()
            wait = self.next_slot - now
            self.next_slot = max(now, self.next_slot) + self.interval
        if wait > 0:
            time.sleep(wait)
        for attempt in range(6):
            try:
                reply = self.inner.complete(system, user, max_tokens=max_tokens)
                break
            except RuntimeError as e:  # per-minute quota on free tiers: wait it out
                msg = str(e).lower()
                if attempt == 5 or ("quota" not in msg and "location is not supported" not in msg):
                    raise
                print(f"  upstream error, waiting 70s ({attempt + 1}/5): {msg[:80]}", file=sys.stderr)
                time.sleep(70)
        self.calls += 1
        self.cache[key] = reply
        with self.cache_path.open("a") as f:
            f.write(json.dumps({"key": key, "reply": reply}, ensure_ascii=False) + "\n")
        return reply


def run_lang(data: dict, lang: str, mem: Memory, verbose: bool) -> dict:
    out: dict = {}
    t0 = 1_700_000_000.0

    # 1. knowledge updates
    ok_n, rows = 0, []
    for i, u in enumerate(data["updates"]):
        uid = f"{lang}-upd{i}"
        old = mem.learn(u["old"][lang], created_at=t0, user_id=uid)
        new = mem.learn(u["new"][lang], created_at=t0 + 180 * DAY, user_id=uid)
        old_ids = {m.id for m in old.added}
        superseded = bool(old_ids) and old_ids <= {m.id for m in new.superseded}
        hits = mem.recall(u["query"][lang], k=3, hops=0, user_id=uid)
        top_new = bool(hits) and hits[0].id in {m.id for m in new.added}
        ok = superseded and top_new
        ok_n += ok
        rows.append((u["new"][lang], ok, superseded, top_new, [m.text for m in new.added], hits[0].text if hits else None))
    out["update_pass"] = ok_n / len(data["updates"])
    out["update_rows"] = rows

    # 2. false supersedes over the independent bank facts
    uid = f"{lang}-bank"
    stored = 0
    for j, b in enumerate(data["bank"]):
        r = mem.learn(b[lang], created_at=t0 + j * DAY, user_id=uid)
        stored += len(r.added)
    sup = [m for m in mem.list(user_id=uid, include_superseded=True) if m.superseded_by is not None]
    out["bank_facts"] = stored
    out["false_supersedes"] = len(sup)
    out["false_rows"] = [(m.text, mem.get(m.superseded_by).text) for m in sup]

    # 3/4. dedup pairs
    same_ok = diff_ok = same_n = diff_n = 0
    pair_rows = []
    for j, p in enumerate(data["dedup_pairs"]):
        uid = f"{lang}-pair{j}"
        a, b = p[lang]
        mem.learn(a, created_at=t0, user_id=uid)
        r = mem.learn(b, created_at=t0 + DAY, user_id=uid)
        active = mem.list(user_id=uid)
        if p["same"]:
            same_n += 1
            ok = not r.added and len(active) == 1
            same_ok += ok
        else:
            diff_n += 1
            ok = bool(r.added) and all(m.superseded_by is None for m in r.added)
            diff_ok += ok
        action = "skip" if not r.added else ("update" if r.superseded else "add")
        pair_rows.append((p["same"], a, b, action, ok))
    out["same_skipped"] = same_ok / same_n
    out["diff_kept"] = diff_ok / diff_n
    out["pair_rows"] = pair_rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--embedder", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--rpm", type=float, default=0)
    ap.add_argument("--data", type=Path, default=HERE / "scenarios" / "v1.json")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    base_url, api_key = os.environ.get("LINKINGMEM_EVAL_BASE_URL"), os.environ.get("LINKINGMEM_EVAL_API_KEY")
    if not base_url or not api_key:
        sys.exit("set LINKINGMEM_EVAL_BASE_URL and LINKINGMEM_EVAL_API_KEY")

    data = json.loads(args.data.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    llm = CachedLLM(OpenAICompatibleLLM(args.model, base_url=base_url, api_key=api_key, max_retries=8),
                    args.out / "learn_cache.jsonl", args.rpm)
    emb = SentenceTransformerEmbedder(args.embedder)
    results = {}
    t = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        for lang in LANGS:
            with Memory(str(Path(tmp) / f"{lang}.lmem"), emb, llm=llm) as mem:
                results[lang] = run_lang(data, lang, mem, args.verbose)
            print(f"  {lang} done ({llm.calls} calls, {llm.cached} cached)", file=sys.stderr)

    lines = [
        "## learn() scenarios (Phase 5)",
        "",
        f"- LLM `{args.model}` · embedder `{emb.name}` · {llm.calls} calls ({llm.cached} cached) · "
        f"{time.perf_counter() - t:.0f}s",
        "",
        "| metric | en | vi |",
        "|---|---|---|",
    ]

    def row(label, fn):
        lines.append(f"| {label} | " + " | ".join(fn(results[l]) for l in LANGS) + " |")

    row("update: old superseded + new top-1 (n=6)", lambda r: f"{r['update_pass']:.2f}")
    row("false supersedes among bank facts", lambda r: f"{r['false_supersedes']} / {r['bank_facts']}")
    row("same-meaning pair skipped (n=5)", lambda r: f"{r['same_skipped']:.2f}")
    row("different-meaning pair kept (n=5)", lambda r: f"{r['diff_kept']:.2f}")
    report = "\n".join(lines)
    print(report)
    if args.verbose:
        for lang in LANGS:
            r = results[lang]
            print(f"\n### {lang} updates (new, pass, superseded, new top-1, learned, top-1)")
            for x in r["update_rows"]:
                print("-", x)
            print(f"### {lang} false supersedes")
            for x in r["false_rows"]:
                print("-", x)
            print(f"### {lang} pairs (same, a, b, action, ok)")
            for x in r["pair_rows"]:
                print("-", x)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (args.out / f"learn_scenarios_{stamp}.md").write_text(report + "\n")
    (args.out / f"learn_scenarios_{stamp}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
