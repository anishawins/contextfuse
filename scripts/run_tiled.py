#!/usr/bin/env python3
"""
Does tiling fix the 224-pixel problem?

Configuration B (SigLIP 2, whole page shrunk to 224x224) scored nDCG@10 0.078.
Here each page is also cut into a 2x3 grid of overlapping tiles (embed_pages.py),
and a page is scored by its best-matching tile (MAX-SIM).

Protocol (same as every other result in this repo):
  - the scoring variant AND the fusion weight are chosen on DEV only
  - everything is reported once on TEST, with bootstrap CIs over queries
  - improvements are tested with a PAIRED bootstrap on the same queries

    python scripts/embed_pages.py --mode full
    python scripts/embed_pages.py --mode tiles --grid 2x3
    python scripts/run_tiled.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _venv_check import require_venv  # noqa: E402
require_venv()

from contextfuse.data import load_vidore_cs                 # noqa: E402
from contextfuse.embed import DEFAULT_CKPT, SigLIPEncoder   # noqa: E402
from contextfuse.fusion import weighted_fusion              # noqa: E402
from contextfuse.lexical import BM25                        # noqa: E402
from contextfuse.metrics import evaluate, ndcg_at_k         # noqa: E402
from contextfuse.splits import split_queries                # noqa: E402
from contextfuse.stats import describe, paired_bootstrap    # noqa: E402

CAND = 100
EMB = ROOT / "data" / "embeddings"
ck = DEFAULT_CKPT.split("/")[-1]

bench = load_vidore_cs("english")
qids = sorted(bench.queries)
dev, test = split_queries({q: bench.need_of[q] for q in qids})
gold = bench.qrels

full = np.load(EMB / f"pages__{ck}__full.npz")
tiles = np.load(EMB / f"pages__{ck}__tiles2x3.npz")
ids = [int(i) for i in full["ids"]]
assert ids == [int(i) for i in tiles["ids"]]
n_pages, per = len(ids), int(tiles["per_page"])

enc = SigLIPEncoder()
q_emb = enc.encode_texts([bench.queries[q] for q in qids])

s_full = q_emb @ full["emb"].T                                    # [Q, pages]
s_tiles = (q_emb @ tiles["emb"].T).reshape(len(qids), n_pages, per)  # [Q, pages, tiles]
variants = {
    "full_page": s_full,
    "max_tile": s_tiles.max(axis=2),
    "full+max_tile": (s_full + s_tiles.max(axis=2)) / 2,
    "mean_tile": s_tiles.mean(axis=2),
}

# how distinguishable are pages? (was 0.795 for full pages)
def mean_pairwise_cos(e):
    sub = e[np.random.default_rng(0).choice(len(e), 400, replace=False)]
    m = sub @ sub.T
    return float((m.sum() - np.trace(m)) / (len(sub) * (len(sub) - 1)))

pairwise = {"full_page": mean_pairwise_cos(full["emb"]),
            "tile_vectors": mean_pairwise_cos(tiles["emb"])}
print("mean pairwise cosine:", {k: round(v, 3) for k, v in pairwise.items()})


def top10(scores_row):
    return [ids[j] for j in np.argsort(-scores_row)[:10]]


def per_query_ndcg(run, qs):
    return [ndcg_at_k(run[q], gold[q], 10) for q in qs]


# ---- 1. choose the dense scoring variant on DEV -------------------------
qi = {q: i for i, q in enumerate(qids)}
dev_scores = {}
for name, S in variants.items():
    run = {q: top10(S[qi[q]]) for q in dev}
    dev_scores[name] = float(np.mean(per_query_ndcg(run, dev)))
best_variant = max(dev_scores, key=dev_scores.get)
print("dev nDCG@10 by variant:", {k: round(v, 4) for k, v in dev_scores.items()},
      "-> chosen:", best_variant)

# ---- 2. dense-only on TEST ---------------------------------------------
dense_test = {name: {q: top10(S[qi[q]]) for q in test} for name, S in variants.items()}
res_dense = {name: evaluate(run, {q: gold[q] for q in test}) for name, run in dense_test.items()}

# ---- 3. fusion with BM25, alpha tuned on DEV for each dense signal -----
bm25 = BM25(bench.images["markdown"], ids)
lex = {q: dict(bm25.search(bench.queries[q], k=CAND)) for q in qids}


def dense_cands(S):
    out = {}
    for q in qids:
        top = np.argsort(-S[qi[q]])[:CAND]
        out[q] = {ids[j]: float(S[qi[q], j]) for j in top}
    return out


fusion = {}
for name in ("full_page", best_variant):
    dc = dense_cands(variants[name])
    best_a, best_s = None, -1
    for a in np.round(np.arange(0, 1.01, 0.05), 2):
        s = np.mean([ndcg_at_k(weighted_fusion([lex[q], dc[q]], [a, 1 - a]), gold[q], 10) for q in dev])
        if s > best_s:
            best_a, best_s = float(a), float(s)
    run = {q: weighted_fusion([lex[q], dc[q]], [best_a, 1 - best_a]) for q in test}
    fusion[name] = {"alpha_bm25": best_a, "dev_ndcg@10": round(best_s, 4), "run": run}

bm25_run = {q: [d for d, _ in sorted(lex[q].items(), key=lambda kv: -kv[1])[:10]] for q in test}
res_bm25 = evaluate(bm25_run, {q: gold[q] for q in test})
res_fusion = {name: evaluate(f["run"], {q: gold[q] for q in test}) for name, f in fusion.items()}

# ---- 4. paired significance on TEST ------------------------------------
sig = {
    f"dense {best_variant} vs full_page": paired_bootstrap(
        per_query_ndcg(dense_test["full_page"], test), per_query_ndcg(dense_test[best_variant], test)),
    f"fusion({best_variant}) vs BM25": paired_bootstrap(
        per_query_ndcg(bm25_run, test), per_query_ndcg(fusion[best_variant]["run"], test)),
    f"fusion({best_variant}) vs fusion(full_page)": paired_bootstrap(
        per_query_ndcg(fusion["full_page"]["run"], test), per_query_ndcg(fusion[best_variant]["run"], test)),
}

print(f"\nTEST (n={len(test)})          nDCG@10   [95% CI]          MRR@10  Recall@10")
rows = [("BM25 (markdown)", res_bm25)] + [(f"dense: {k}", v) for k, v in res_dense.items()] + \
       [(f"fusion BM25 + {k} (a={fusion[k]['alpha_bm25']})", v) for k, v in res_fusion.items()]
for name, r in rows:
    n = r["ndcg@10"]
    print(f"  {name:<40} {n['mean']:.4f} [{n['lo']:.3f},{n['hi']:.3f}]  {r['mrr@10']['mean']:.4f}  {r['recall@10']['mean']:.4f}")
for k, v in sig.items():
    print(describe(k.split(" vs ")[1], k.split(" vs ")[0], v))

(ROOT / "results" / "tiled_dense.json").write_text(json.dumps({
    "tag": "tiled_dense",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "protocol": {"grid": "2x3", "tile_overlap": 0.10, "variant_selected_on": "dev",
                 "chosen_variant": best_variant, "dev_ndcg@10_by_variant": dev_scores,
                 "alpha_tuned_on": "dev", "dev_n": len(dev), "test_n": len(test),
                 "fusion_alpha_bm25": {k: v["alpha_bm25"] for k, v in fusion.items()}},
    "mean_pairwise_cosine": pairwise,
    "metrics": {"bm25": res_bm25, **{f"dense_{k}": v for k, v in res_dense.items()},
                **{f"fusion_{k}": v for k, v in res_fusion.items()}},
    "significance": sig,
}, indent=2))
print("\nsaved -> results/tiled_dense.json")
