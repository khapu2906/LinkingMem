#!/usr/bin/env python3
"""LoCoMo retrieval eval for linkingmem-agent — tier A, no LLM, no API key.

For every LoCoMo conversation: ingest each dialogue turn as one memory, then
for every question check whether `Memory.recall` returns the turns that the
dataset marks as evidence. Reports evidence recall@k and all-evidence hit@k,
overall and per question category, for several recall configurations.

Dataset: LoCoMo (Maharana et al., ACL 2024), github.com/snap-research/locomo,
CC BY-NC 4.0 — used here for non-commercial evaluation only; the file is
downloaded on first run and never committed.

    sdk/python/.venv/bin/python -I bench/eval/locomo_retrieval.py
    ... --embedder BAAI/bge-small-en-v1.5 --ks 5,10,20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from linkingmem_agent import Memory, SentenceTransformerEmbedder

HERE = Path(__file__).resolve().parent
DATA_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
DATA_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
MAIN = (1, 2, 3, 4)  # adversarial (5) reported separately

CALENDAR = {
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
}


# ── data ─────────────────────────────────────────────────────────────────────

def load_dataset(path: Path) -> list[dict]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading LoCoMo → {path}", file=sys.stderr)
        urllib.request.urlretrieve(DATA_URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        sys.exit(f"{path}: sha256 {digest} != expected {DATA_SHA256} (dataset changed?)")
    return json.loads(path.read_text())


def sessions(conv: dict) -> list[tuple[int, datetime, list[dict]]]:
    out = []
    for key, turns in conv.items():
        m = re.fullmatch(r"session_(\d+)", key)
        if m and isinstance(turns, list):
            n = int(m.group(1))
            when = datetime.strptime(conv[f"session_{n}_date_time"], "%I:%M %p on %d %B, %Y")
            out.append((n, when, turns))
    return sorted(out)


def turn_text(t: dict) -> str:
    text = f"{t['speaker']}: {t['text']}"
    if t.get("blip_caption"):
        text += f" [shares a photo: {t['blip_caption']}]"
    return text


def evidence_ids(q: dict) -> set[str]:
    # a few labels are malformed, e.g. "D8:6; D9:17" or "D9:1 D4:4"
    return set(re.findall(r"D\d+:\d+", " ".join(q.get("evidence") or [])))


# ── heuristic entity extraction (no LLM) ─────────────────────────────────────

def candidate_entities(text: str) -> list[str]:
    """Capitalised word runs that do not start a sentence, minus calendar
    words and first-person 'I' forms."""
    ents = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        words = re.findall(r"[A-Za-z][\w'-]*", sentence)
        run: list[str] = []
        for i, w in enumerate(words):
            ok = i > 0 and w[0].isupper() and w not in CALENDAR and not re.fullmatch(r"I('\w+)?", w)
            if ok:
                run.append(w)
            elif run:
                ents.append(" ".join(run))
                run = []
        if run:
            ents.append(" ".join(run))
    return ents


def extract_entities(turns: list[tuple[str, str]], speakers: set[str], max_df: float) -> dict[str, list[str]]:
    """Per turn id → entities, dropping speaker names and hub entities that
    appear in more than `max_df` of the conversation's turns."""
    raw = {tid: {e for e in candidate_entities(text) if e.split()[0] not in speakers} for tid, text in turns}
    df = Counter(e.lower() for ents in raw.values() for e in ents)
    limit = max(2, int(max_df * len(turns)))
    return {tid: sorted(e for e in ents if df[e.lower()] <= limit) for tid, ents in raw.items()}


# ── embedder with a cache (queries repeat across configs) ────────────────────

class CachedEmbedder:
    def __init__(self, inner):
        self.inner, self._cache, self._qcache = inner, {}, {}

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def dim(self) -> int:
        return self.inner.dim

    @staticmethod
    def _cached(cache, fn, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            for t, v in zip(missing, fn(missing)):
                cache[t] = [float(x) for x in v]
        return [cache[t] for t in texts]

    def embed(self, texts):
        return self._cached(self._cache, self.inner.embed, texts)

    def embed_query(self, texts):
        return self._cached(self._qcache, self.inner.embed_query, texts)


# ── eval ─────────────────────────────────────────────────────────────────────

CONFIGS = [
    # name, uses entity links, hops, seed fraction of k, expansion types
    ("vector", False, 0, 1.0, ()),
    ("entities seed=k", True, 1, 1.0, ("entities",)),
    ("entities seed=k/2", True, 1, 0.5, ("entities",)),
    ("session seed=k", False, 1, 1.0, ("session",)),
    ("session seed=k/2", False, 1, 0.5, ("session",)),
    ("ent+session seed=k/2", True, 1, 0.5, ("entities", "session")),
]


# (k, window): plain top-k vs. smaller k with session neighbours attached
WINDOWS = [(5, 0), (10, 0), (20, 0), (30, 0), (5, 1), (10, 1), (5, 2), (10, 2), (5, 3)]


def build(sample: dict, embedder, root: Path, with_entities: bool, max_df: float) -> tuple[Memory, int]:
    conv = sample["conversation"]
    speakers = {conv["speaker_a"].split()[0], conv["speaker_b"].split()[0]}
    sess = sessions(conv)
    all_turns = [(t["dia_id"], turn_text(t)) for _, _, turns in sess for t in turns]
    ents = extract_entities(all_turns, speakers, max_df) if with_entities else {}
    mem = Memory(
        str(root / f"{sample['sample_id']}-{'ent' if with_entities else 'vec'}.lmem"),
        embedder,
        user_id=sample["sample_id"],
        recency_weight=0.0,      # dialogue dates are years old; keep ranking time-independent
        importance_weight=0.0,
    )
    n_links = 0
    for n, when, turns in sess:
        items = []
        for i, t in enumerate(turns):
            e = ents.get(t["dia_id"], [])
            n_links += len(e)
            items.append({
                "text": turn_text(t),
                "created_at": (when + timedelta(seconds=i)).timestamp(),
                "metadata": {"dia_id": t["dia_id"]},
                "entities": e,
            })
        mem.remember_many(items, session_id=f"session_{n}", dedup="off")
    return mem, n_links


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data" / "locomo10.json")
    ap.add_argument("--embedder", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--query-prompt", default=None, help="instruction prepended to queries (e.g. for BGE)")
    ap.add_argument("--ks", default="5,10,20")
    ap.add_argument("--max-df", type=float, default=0.05, help="drop entities in more than this share of turns")
    ap.add_argument("--limit", type=int, default=None, help="only the first N conversations (smoke test)")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]

    data = load_dataset(args.data)[: args.limit]
    t0 = time.perf_counter()
    embedder = CachedEmbedder(SentenceTransformerEmbedder(args.embedder, query_prompt=args.query_prompt))
    print(f"embedder {embedder.name} (dim {embedder.dim}) loaded in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    # results[config][k] → list of (category, recall, all_hit)
    results: dict[str, dict[int, list[tuple[int, float, bool]]]] = defaultdict(lambda: defaultdict(list))
    latency: dict[str, list[float]] = defaultdict(list)
    # wresults[(k, w)] → list of (category, recall, all_hit, context turns, context words)
    wresults: dict[tuple[int, int], list[tuple[int, float, bool, int, int]]] = defaultdict(list)
    stats = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        for sample in data:
            dbs = {}
            for with_ent in (False, True):
                t = time.perf_counter()
                dbs[with_ent], links = build(sample, embedder, Path(tmp), with_ent, args.max_df)
                stats["ingest_s"] += time.perf_counter() - t
                stats["entity_links"] += links
            stats["turns"] += dbs[False].count()
            for q in sample["qa"]:
                ev = evidence_ids(q)
                if not ev:
                    stats["skipped_no_evidence"] += 1
                    continue
                stats["questions"] += 1
                for name, with_ent, hops, frac, expand in CONFIGS:
                    for k in ks:
                        t = time.perf_counter()
                        got = dbs[with_ent].recall(
                            q["question"], k=k, hops=hops, seed_k=max(1, round(k * frac)), expand=expand or ("entities",)
                        )
                        latency[name].append(time.perf_counter() - t)
                        ids = {m.metadata.get("dia_id") for m in got}
                        results[name][k].append((q["category"], len(ev & ids) / len(ev), ev <= ids))
                for k, w in WINDOWS:
                    got = dbs[False].recall(q["question"], k=k, hops=0, window=w)
                    ctx = {m.metadata.get("dia_id"): m.text for g in got for m in (g, *g.window)}
                    words = sum(len(t.split()) for t in ctx.values())
                    ids = set(ctx)
                    wresults[(k, w)].append((q["category"], len(ev & ids) / len(ev), ev <= ids, len(ctx), words))
            for m in dbs.values():
                m.close()
            print(f"  {sample['sample_id']}: done", file=sys.stderr)

    def agg(rows, cats):
        sel = [r for r in rows if r[0] in cats]
        if not sel:
            return float("nan"), float("nan"), 0
        return statistics.fmean(r[1] for r in sel), statistics.fmean(r[2] for r in sel), len(sel)

    lines = [
        "## LoCoMo retrieval (tier A, no LLM)",
        "",
        f"- embedder: `{embedder.name}`" + (f" · query prompt: `{args.query_prompt}`" if args.query_prompt else "")
        + f" · conversations: {len(data)} · turns: {stats['turns']} · "
        f"questions: {stats['questions']} (skipped {stats['skipped_no_evidence']} without evidence)",
        f"- heuristic entity links: {stats['entity_links']} (max_df={args.max_df}) · "
        f"ingest (both DBs): {stats['ingest_s']:.1f}s",
        "",
        "### Categories 1–4 — evidence recall@k / all-evidence hit@k",
        "",
        "| config | " + " | ".join(f"R@{k} | Hit@{k}" for k in ks) + " | recall p50 |",
        "|---|" + "---|---|" * len(ks) + "---|",
    ]
    for name, *_ in CONFIGS:
        cells = []
        for k in ks:
            r, h, _ = agg(results[name][k], MAIN)
            cells += [f"{r:.3f}", f"{h:.3f}"]
        p50 = statistics.median(latency[name]) * 1000
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {p50:.1f} ms |")
    kmid = 10 if 10 in ks else ks[len(ks) // 2]
    lines += ["", f"### Per category — evidence recall@{kmid}", "",
              "| config | " + " | ".join(f"{CATEGORIES[c]} (n)" for c in CATEGORIES) + " |",
              "|---|" + "---|" * len(CATEGORIES)]
    for name, *_ in CONFIGS:
        cells = []
        for c in CATEGORIES:
            r, _, n = agg(results[name][kmid], (c,))
            cells.append(f"{r:.3f} ({n})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "### Context budget — top-k vs. top-k + session window (categories 1–4)", "",
              "| k | window | avg turns in context | avg words | evidence recall | all-evidence hit | multi-hop recall |",
              "|---|---|---|---|---|---|---|"]
    for k, w in WINDOWS:
        rows = [r for r in wresults[(k, w)] if r[0] in MAIN]
        mh = [r for r in rows if r[0] == 1]
        lines.append(
            f"| {k} | {w} | {statistics.fmean(r[3] for r in rows):.1f} | {statistics.fmean(r[4] for r in rows):.0f} | "
            f"{statistics.fmean(r[1] for r in rows):.3f} | {statistics.fmean(r[2] for r in rows):.3f} | "
            f"{statistics.fmean(r[1] for r in mh):.3f} |"
        )
    report = "\n".join(lines)
    print(report)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^\w.-]+", "_", args.embedder)
    (args.out / f"locomo_retrieval_{slug}_{stamp}.md").write_text(report + "\n")
    raw = {name: {k: rows for k, rows in per_k.items()} for name, per_k in results.items()}
    (args.out / f"locomo_retrieval_{slug}_{stamp}.json").write_text(
        json.dumps({"args": {**vars(args), "data": str(args.data), "out": str(args.out)}, "stats": stats, "rows": raw})
    )


if __name__ == "__main__":
    main()
