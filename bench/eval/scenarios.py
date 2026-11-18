#!/usr/bin/env python3
"""Tier-B feature scenarios for linkingmem-agent — bilingual (en / vi), no LLM.

Runs the project-owned golden set in `scenarios/v1.json` through the real
`Memory` API and reports, per language:

- paraphrase recall:   is the right memory top-1 / in the top-3?
- abstention signal:   do unanswerable questions get lower top-1 similarity
                       than answerable ones (AUC, suggested `min_score`)?
- knowledge updates:   does the newer fact outrank the older one?
- scope isolation:     does any recall for one user ever surface another
                       user's memory (with graph expansion + windows on)? Must be 0.
- dedup threshold:     which pairs would merge at 0.85 / 0.90 / 0.95; a merge of
                       a "different" pair (e.g. likes vs dislikes) loses data.

    sdk/python/.venv/bin/python -I bench/eval/scenarios.py
    ... --embedder sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

from linkingmem_agent import Memory, SentenceTransformerEmbedder

HERE = Path(__file__).resolve().parent
LANGS = ("en", "vi")
DAY = 86400.0


def unit(v):
    v = [float(x) for x in v]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cos(a, b):
    return sum(x * y for x, y in zip(unit(a), unit(b)))


def auc(pos: list[float], neg: list[float]) -> float:
    """P(random answerable score > random unanswerable score)."""
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def run_lang(data: dict, lang: str, embedder, tmp: Path) -> dict:
    out: dict = {}
    mem = Memory(str(tmp / f"{lang}.lmem"), embedder, user_id="u1")
    now = time.time()

    # bank for u1 (one session, so windows have neighbours) + another user
    ids = [m.id for m in mem.remember_many(
        [{"text": b[lang], "entities": b["entities"], "created_at": now - 30 * DAY + i} for i, b in enumerate(data["bank"])],
        session_id="s1", dedup="off")]
    other_ids = {m.id for m in mem.remember_many(
        [{"text": b[lang], "entities": b["entities"], "created_at": now - 30 * DAY + i} for i, b in enumerate(data["other_user_bank"])],
        user_id="u2", session_id="s1", dedup="off")}

    # 1. paraphrase recall
    top1 = top3 = 0
    misses = []
    pos_sims = []
    for q in data["recall"]:
        res = mem.recall(q[lang], k=3, hops=0)
        want = ids[q["answer"]]
        top1 += bool(res) and res[0].id == want
        top3 += want in [r.id for r in res]
        pos_sims.append(res[0].similarity if res else 0.0)
        if not res or res[0].id != want:
            misses.append((q[lang], data["bank"][q["answer"]][lang], res[0].text if res else None))
    n = len(data["recall"])
    out["recall@1"] = top1 / n
    out["recall@3"] = top3 / n
    out["misses"] = misses

    # 2. abstention signal
    neg_sims = []
    for q in data["unanswerable"]:
        res = mem.recall(q[lang], k=1, hops=0)
        neg_sims.append(res[0].similarity if res else 0.0)
    out["abstain_auc"] = auc(pos_sims, neg_sims)
    out["sim_answerable_mean"] = sum(pos_sims) / len(pos_sims)
    out["sim_unanswerable_mean"] = sum(neg_sims) / len(neg_sims)
    # threshold maximising balanced accuracy (descriptive only — tiny set)
    cands = sorted(set(pos_sims + neg_sims))
    best = max(cands, key=lambda t: (sum(p >= t for p in pos_sims) / len(pos_sims) + sum(x < t for x in neg_sims) / len(neg_sims)))
    out["abstain_threshold"] = best
    out["abstain_bal_acc"] = (sum(p >= best for p in pos_sims) / len(pos_sims) + sum(x < best for x in neg_sims) / len(neg_sims)) / 2

    # 3. scope isolation (graph expansion + windows on), both directions
    leaks = 0
    queries = [q[lang] for q in data["recall"]] + [q[lang] for q in data["unanswerable"]]
    for qtext in queries:
        for uid, foreign in (("u1", other_ids), ("u2", set(ids))):
            res = mem.recall(qtext, k=5, hops=2, expand=["entities", "session"], window=2, user_id=uid)
            seen = {r.id for r in res} | {w.id for r in res for w in r.window}
            leaks += len(seen & foreign)
    out["scope_leaks"] = leaks
    out["scope_queries"] = len(queries) * 2

    # 4. knowledge updates (old 180 days ago, new 3 days ago), separate user
    upd_ok = 0
    upd_rows = []
    for i, u in enumerate(data["updates"]):
        uid = f"upd{i}"
        old = mem.remember(u["old"][lang], created_at=now - 180 * DAY, user_id=uid, dedup="off")
        new = mem.remember(u["new"][lang], created_at=now - 3 * DAY, user_id=uid, dedup="off")
        res = mem.recall(u["query"][lang], k=2, hops=0, user_id=uid)
        order = [r.id for r in res]
        ok = bool(order) and order[0] == new.id
        upd_ok += ok
        sims = {r.id: round(r.similarity, 3) for r in res}
        upd_rows.append((u["query"][lang], ok, sims.get(new.id), sims.get(old.id)))
    out["update_new_first"] = upd_ok / len(data["updates"])
    out["update_rows"] = upd_rows

    # 5. dedup threshold sweep on raw embedding similarity
    pairs = []
    for p in data["dedup_pairs"]:
        a, b = p[lang]
        va, vb = embedder.embed([a, b])
        pairs.append((p["same"], cos(va, vb), a, b))
    sweep = {}
    for t in (0.85, 0.90, 0.95):
        tp = sum(s and sim >= t for s, sim, *_ in pairs)
        fp = sum((not s) and sim >= t for s, sim, *_ in pairs)
        fn = sum(s and sim < t for s, sim, *_ in pairs)
        sweep[t] = (tp, fp, fn)
    out["dedup_sweep"] = sweep
    out["dedup_pairs"] = pairs
    mem.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedder", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--data", type=Path, default=HERE / "scenarios" / "v1.json")
    ap.add_argument("--verbose", action="store_true", help="print misses and per-pair details")
    args = ap.parse_args()

    data = json.loads(args.data.read_text())
    embedder = SentenceTransformerEmbedder(args.embedder)
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        for lang in LANGS:
            res[lang] = run_lang(data, lang, embedder, Path(tmp))

    print(f"## Tier-B scenarios v{data['version']} — `{embedder.name}`\n")
    print("| check | en | vi |")
    print("|---|---|---|")
    row = lambda label, f: print(f"| {label} | {f(res['en'])} | {f(res['vi'])} |")
    row("paraphrase recall@1 (n=20)", lambda r: f"{r['recall@1']:.2f}")
    row("paraphrase recall@3", lambda r: f"{r['recall@3']:.2f}")
    row("abstention AUC (20 vs 8)", lambda r: f"{r['abstain_auc']:.2f}")
    row("top-1 sim answerable / unanswerable", lambda r: f"{r['sim_answerable_mean']:.2f} / {r['sim_unanswerable_mean']:.2f}")
    row("best min_score (bal. acc)", lambda r: f"{r['abstain_threshold']:.2f} ({r['abstain_bal_acc']:.2f})")
    row("update: newer fact ranked first (n=6)", lambda r: f"{r['update_new_first']:.2f}")
    row("scope leaks (must be 0)", lambda r: f"{r['scope_leaks']} / {r['scope_queries']} recalls")
    for t in (0.85, 0.90, 0.95):
        row(f"dedup @≥{t}: merged same / **wrong merges** / missed", lambda r, t=t: "{} / **{}** / {}".format(*r["dedup_sweep"][t]))

    if args.verbose:
        for lang in LANGS:
            r = res[lang]
            print(f"\n### {lang}: recall misses")
            for q, want, got in r["misses"]:
                print(f"- Q: {q}\n  want: {want}\n  got:  {got}")
            print(f"\n### {lang}: updates (query, new first?, sim new, sim old)")
            for row_ in r["update_rows"]:
                print(f"- {row_}")
            print(f"\n### {lang}: dedup pairs (same?, sim)")
            for same, sim, a, b in sorted(r["dedup_pairs"], key=lambda x: -x[1]):
                print(f"- {'SAME' if same else 'diff'} {sim:.3f}  {a!r} ~ {b!r}")
    if any(res[l]["scope_leaks"] for l in LANGS):
        sys.exit("scope leak detected")


if __name__ == "__main__":
    main()
