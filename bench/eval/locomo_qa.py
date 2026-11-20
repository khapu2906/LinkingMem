#!/usr/bin/env python3
"""LoCoMo answer-accuracy eval for linkingmem-agent (Phase 4b-2) — needs an LLM.

Pipeline per question: `Memory.recall` → dated context → answer model (any
OpenAI-compatible chat endpoint) → LLM judge (CORRECT / WRONG vs. the gold
answer) + LoCoMo token-F1. Questions are a stratified random sample of
categories 1–4 (adversarial excluded).

Endpoint and key come from the environment, never from files:

    export LINKINGMEM_EVAL_BASE_URL=https://…/v1
    export LINKINGMEM_EVAL_API_KEY=sk-…
    sdk/python/.venv/bin/python -I bench/eval/locomo_qa.py --model documentor --per-category 10

Responses are cached in bench/eval/results/qa_cache.jsonl (git-ignored), so a
rerun with the same prompts makes no new calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import string
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # sibling module (scripts dir, not the data dir)
from locomo_retrieval import CATEGORIES, CachedEmbedder, build, load_dataset, sessions, turn_text  # noqa: E402

from linkingmem_agent import Memory, SentenceTransformerEmbedder  # noqa: E402

ANSWER_SYSTEM = (
    "You answer questions about a long conversation between two people, using only the "
    "memory excerpts provided. Each excerpt starts with the date it was said. "
    "Answer with a short phrase, not a full sentence. For 'when' questions, give an absolute "
    "date or period, resolving relative expressions (e.g. 'last week') against the excerpt date. "
    "If the excerpts do not contain the answer, reply exactly: Not mentioned."
)
JUDGE_SYSTEM = (
    "You grade answers to questions about a conversation. Compare the GENERATED answer with the "
    "GOLD answer. Mark CORRECT if it conveys the same information — be lenient about wording, "
    "format, extra detail, and equivalent dates (e.g. '7 May 2023' vs 'the day before 8 May 2023'). "
    "Mark WRONG if it contradicts the gold answer, misses its key information, or says the "
    "information is not mentioned. Reply with exactly one word: CORRECT or WRONG."
)


# ── OpenAI-compatible client (stdlib only) ───────────────────────────────────

_QUOTA = re.compile(r"quota|rate.?limit", re.I)  # often per-minute: wait, then retry a few times
_FATAL = re.compile(r"insufficient|balance|credit", re.I)  # out of money: stop now
QUOTA_WAITS = 4
# router-side errors that come back as 4xx but succeed on retry (another upstream key / region)
_TRANSIENT = re.compile(r"location is not supported", re.I)


class FatalAPIError(RuntimeError):
    """Quota / balance exhausted: retrying will not help, stop the whole run."""


class Client:
    def __init__(self, base_url: str, api_key: str, cache_path: Path, concurrency: int, rpm: float = 0):
        self.base_url, self.api_key = base_url.rstrip("/"), api_key
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        if cache_path.exists():
            for line in cache_path.read_text().splitlines():
                rec = json.loads(line)
                self.cache[rec["key"]] = rec["response"]
        self.lock = threading.Lock()
        self.sem = threading.Semaphore(concurrency)
        self.stats = Counter()
        self.models = Counter()
        self.abort = threading.Event()
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self.next_slot = 0.0

    def chat(self, model: str, system: str, user: str, max_tokens: int) -> str:
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        with self.lock:
            hit = self.cache.get(key)
        if hit is None:
            if self.abort.is_set():
                raise FatalAPIError("run aborted")
            hit = self._post(body)
            with self.lock:
                self.cache[key] = hit
                with self.cache_path.open("a") as f:
                    f.write(json.dumps({"key": key, "response": hit}) + "\n")
                self.stats["calls"] += 1
        else:
            with self.lock:
                self.stats["cached"] += 1
        with self.lock:
            self.models[hit.get("model", "?")] += 1
            for k, v in (hit.get("usage") or {}).items():
                if isinstance(v, int):
                    self.stats[k] += v
        return (hit["choices"][0]["message"].get("content") or "").strip()

    def _post(self, body: dict) -> dict:
        data = json.dumps(body).encode()
        delay, quota_waits = 2.0, 0
        for attempt in range(6 + QUOTA_WAITS):
            self._throttle()
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=data,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
            try:
                with self.sem, urllib.request.urlopen(req, timeout=180) as r:
                    resp = json.loads(r.read())
                if "choices" in resp:
                    return resp
                err = resp.get("error", resp)
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code not in (408, 409, 429) and e.code < 500 and not _TRANSIENT.search(err):
                    raise RuntimeError(err) from e
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                err = repr(e)
            if _FATAL.search(str(err)) or (_QUOTA.search(str(err)) and quota_waits >= QUOTA_WAITS):
                self.abort.set()
                raise FatalAPIError(str(err))
            with self.lock:
                self.stats["retries"] += 1
            if _QUOTA.search(str(err)):
                quota_waits += 1
                print(f"  quota hit, waiting 65s ({quota_waits}/{QUOTA_WAITS})", file=sys.stderr)
                time.sleep(65)
                continue
            time.sleep(delay)
            delay *= 2
        raise RuntimeError(f"giving up after retries: {err}")

    def _throttle(self) -> None:
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            wait = self.next_slot - now
            self.next_slot = max(now, self.next_slot) + self.interval
        if wait > 0:
            time.sleep(wait)


class ClientLLM:
    """`linkingmem_agent.LLM` adapter over the cached, throttled eval client."""

    def __init__(self, client: Client, model: str):
        self.client, self.model = client, model

    @property
    def name(self) -> str:
        return self.model

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> str:
        return self.client.chat(self.model, system, user, max_tokens)


def build_memory(sample: dict, embedder, root: Path, mode: str, llm: ClientLLM | None) -> Memory:
    """turns: every dialogue turn is a memory (Phase 4 baseline).
    facts: `Memory.learn` per session (Phase 5). both: turns + learned facts."""
    if mode == "turns" or mode == "both":
        mem = build(sample, embedder, root, False, 0.05)[0]
        if mode == "turns":
            return mem
    else:
        mem = Memory(str(root / f"{sample['sample_id']}-facts.lmem"), embedder, user_id=sample["sample_id"],
                     recency_weight=0.0, importance_weight=0.0)
    mem.llm = llm
    for n, when, turns in sessions(sample["conversation"]):
        mem.learn("\n".join(turn_text(t) for t in turns), created_at=when.timestamp(), session_id=f"session_{n}")
    return mem


# ── scoring ──────────────────────────────────────────────────────────────────

def _norm_tokens(s: str) -> list[str]:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return s.split()


def token_f1(pred: str, gold: str) -> float:
    p, g = _norm_tokens(pred), _norm_tokens(gold)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def context_for(mem, question: str, k: int, window: int) -> tuple[str, int]:
    hits = mem.recall(question, k=k, hops=0, window=window)
    items = {m.id: m for h in hits for m in (h, *h.window)}
    ordered = sorted(items.values(), key=lambda m: (m.created_at, m.id))
    lines = [f"[{datetime.fromtimestamp(m.created_at).strftime('%d %B %Y')}] {m.text}" for m in ordered]
    text = "\n".join(lines)
    return text, len(text.split())


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="answer model id on the endpoint")
    ap.add_argument("--judge-model", default=None, help="judge model id (default: same as --model)")
    ap.add_argument("--embedder", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--per-category", type=int, default=10, help="questions sampled per category 1-4 (0 = all)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--configs", default="k10,k10w1", help="comma list of k<K>[w<W>], e.g. k10,k20,k10w1")
    ap.add_argument("--memory", choices=("turns", "facts", "both"), default="turns",
                    help="what is stored: raw turns (Phase 4), learn() facts (Phase 5), or both")
    ap.add_argument("--learn-model", default=None, help="model for learn() (default: --model)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--rpm", type=float, default=0, help="max requests per minute (0 = unlimited)")
    ap.add_argument("--data", type=Path, default=HERE / "data" / "locomo10.json")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()

    base_url = os.environ.get("LINKINGMEM_EVAL_BASE_URL")
    api_key = os.environ.get("LINKINGMEM_EVAL_API_KEY")
    if not base_url or not api_key:
        sys.exit("set LINKINGMEM_EVAL_BASE_URL and LINKINGMEM_EVAL_API_KEY")
    judge_model = args.judge_model or args.model
    configs = []
    for c in args.configs.split(","):
        m = re.fullmatch(r"k(\d+)(?:w(\d+))?", c.strip())
        if not m:
            sys.exit(f"bad config {c!r}")
        configs.append((c.strip(), int(m.group(1)), int(m.group(2) or 0)))

    data = load_dataset(args.data)
    rng = random.Random(args.seed)
    pool = defaultdict(list)
    for si, s in enumerate(data):
        for q in s["qa"]:
            if q["category"] in (1, 2, 3, 4) and str(q.get("answer", "")).strip():
                pool[q["category"]].append((si, q))
    sample = []
    for c in (1, 2, 3, 4):
        qs = pool[c]
        sample += qs if args.per_category == 0 else rng.sample(qs, min(args.per_category, len(qs)))
    needed = sorted({si for si, _ in sample})

    args.out.mkdir(parents=True, exist_ok=True)
    client = Client(base_url, api_key, args.out / "qa_cache.jsonl", args.concurrency, args.rpm)
    embedder = CachedEmbedder(SentenceTransformerEmbedder(args.embedder))
    print(f"{len(sample)} questions from {len(needed)} conversations · answer={args.model} judge={judge_model} "
          f"· embedder={embedder.name} · memory={args.memory}", file=sys.stderr)

    rows = []  # (config, category, judge_ok, f1, ctx_words, question, gold, pred)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        llm = ClientLLM(client, args.learn_model or args.model)
        try:
            built = [build_memory(data[si], embedder, Path(tmp), args.memory, llm) for si in needed]
        except FatalAPIError as e:
            sys.exit(f"stopped while building memory ({client.stats['calls']} new calls cached): {e}")
        dbs = dict(zip(needed, built))
        n_mem = sum(m.count() for m in built)
        print(f"memory built: {n_mem} memories ({client.stats['calls']} LLM calls)", file=sys.stderr)
        jobs = []
        for name, k, w in configs:
            for si, q in sample:
                ctx, words = context_for(dbs[si], q["question"], k, w)
                jobs.append((name, q, ctx, words))

        def run(job):
            name, q, ctx, words = job
            pred = client.chat(args.model, ANSWER_SYSTEM, f"Memory excerpts:\n{ctx}\n\nQuestion: {q['question']}\nAnswer:", 200)
            gold = str(q["answer"])
            verdict = client.chat(
                judge_model, JUDGE_SYSTEM,
                f"QUESTION: {q['question']}\nGOLD: {gold}\nGENERATED: {pred}\nVerdict:", 10,
            )
            ok = bool(re.search(r"\bCORRECT\b", verdict.upper())) and not re.search(r"\bWRONG\b", verdict.upper())
            return (name, q["category"], ok, token_f1(pred, gold), words, q["question"], gold, pred)

        try:
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                for i, r in enumerate(ex.map(run, jobs), 1):
                    rows.append(r)
                    if i % 20 == 0:
                        print(f"  {i}/{len(jobs)}", file=sys.stderr)
        except FatalAPIError as e:
            for m in dbs.values():
                m.close()
            sys.exit(f"stopped after {len(rows)}/{len(jobs)} jobs ({client.stats['calls']} new calls cached): {e}")
        for m in dbs.values():
            m.close()
    elapsed = time.perf_counter() - t0

    lines = [
        "## LoCoMo answer accuracy (Phase 4b-2)",
        "",
        f"- answer model `{args.model}`, judge `{judge_model}` · served by: "
        + ", ".join(f"`{m}` ×{n}" for m, n in client.models.most_common()),
        f"- memory `{args.memory}` ({n_mem} memories{', learn model `' + llm.name + '`' if args.memory != 'turns' else ''}) · "
        f"embedder `{embedder.name}` · {len(sample)} questions ({args.per_category or 'all'} per category 1–4, seed {args.seed})",
        f"- calls {client.stats['calls']} (cached {client.stats['cached']}, retries {client.stats['retries']}) · "
        f"tokens in {client.stats['prompt_tokens']:,} / out {client.stats['completion_tokens']:,} · {elapsed:.0f}s",
        "",
        "| config | judge accuracy | token F1 | avg context words | "
        + " | ".join(f"{CATEGORIES[c]} acc" for c in (1, 2, 3, 4)) + " |",
        "|---|---|---|---|" + "---|" * 4,
    ]
    for name, *_ in configs:
        rs = [r for r in rows if r[0] == name]
        per = []
        for c in (1, 2, 3, 4):
            cr = [r for r in rs if r[1] == c]
            per.append(f"{statistics.fmean(r[2] for r in cr):.2f} ({len(cr)})" if cr else "–")
        lines.append(
            f"| {name} | **{statistics.fmean(r[2] for r in rs):.3f}** | {statistics.fmean(r[3] for r in rs):.3f} | "
            f"{statistics.fmean(r[4] for r in rs):.0f} | " + " | ".join(per) + " |"
        )
    report = "\n".join(lines)
    print(report)
    if len(client.models) > 1:
        print("\nWARNING: the endpoint served more than one model — results mix models.", file=sys.stderr)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (args.out / f"locomo_qa_{stamp}.md").write_text(report + "\n")
    (args.out / f"locomo_qa_{stamp}.jsonl").write_text(
        "\n".join(json.dumps(dict(zip(("config", "category", "correct", "f1", "ctx_words", "question", "gold", "pred"), r)), ensure_ascii=False) for r in rows) + "\n"
    )


if __name__ == "__main__":
    main()
