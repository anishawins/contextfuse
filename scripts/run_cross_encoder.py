#!/usr/bin/env python3
"""
Does a PRE-TRAINED text reranker beat the 433-parameter feature reranker?

A cross-encoder reads the query and the page text TOGETHER through one
transformer (every query word attends to every page word) and outputs one
relevance score. It is far more expensive than BM25 or a dot product - one
transformer pass per (query, page) pair - so it only reranks a short list.

Here: ms-marco-MiniLM-L-6-v2 (22M parameters, trained on MS MARCO web search),
used zero-shot on ViDoRe page markdown. First stage = BM25 + tiled SigLIP
fusion (results/tiled_dense.json). Rerank depth chosen on DEV.

    python scripts/run_cross_encoder.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _venv_check import require_venv  # noqa: E402
require_venv()

from sentence_transformers import CrossEncoder              # noqa: E402

from contextfuse.data import load_vidore_cs                 # noqa: E402
from contextfuse.embed import DEFAULT_CKPT, SigLIPEncoder   # noqa: E402
from contextfuse.fusion import weighted_fusion              # noqa: E402
from contextfuse.lexical import BM25                        # noqa: E402
from contextfuse.metrics import evaluate, ndcg_at_k         # noqa: E402
from contextfuse.splits import split_queries                # noqa: E402
from contextfuse.stats import describe, paired_bootstrap    # noqa: E402

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_DEPTH, CAND = 50, 100
EMB = ROOT / "data" / "embeddings"
ck = DEFAULT_CKPT.split("/")[-1]
prev = json.loads((ROOT / "results" / "tiled_dense.json").read_text())
ALPHA = prev["protocol"]["fusion_alpha_bm25"]["max_tile"]          # tuned on dev earlier

bench = load_vidore_cs("english")
qids = sorted(bench.queries)
dev, test = split_queries({q: bench.need_of[q] for q in qids})
gold = bench.qrels
md = bench.images["markdown"]

tiles = np.load(EMB / f"pages__{ck}__tiles2x3.npz")
ids = [int(i) for i in tiles["ids"]]
text_of = dict(zip(ids, md))
per = int(tiles["per_page"])
q_emb = SigLIPEncoder().encode_texts([bench.queries[q] for q in qids])
S = (q_emb @ tiles["emb"].T).reshape(len(qids), len(ids), per).max(axis=2)
bm25 = BM25(md, ids)

first = {}
for i, q in enumerate(qids):
    lex = dict(bm25.search(bench.queries[q], k=CAND))
    top = np.argsort(-S[i])[:CAND]
    dense = {ids[j]: float(S[i, j]) for j in top}
    first[q] = weighted_fusion([lex, dense], [ALPHA, 1 - ALPHA], k=MAX_DEPTH)

ce = CrossEncoder(CE_MODEL, max_length=512)
t0 = time.time()
ce_score = {}
for q in qids:
    pairs = [(bench.queries[q], text_of[d] or "") for d in first[q]]
    ce_score[q] = dict(zip(first[q], ce.predict(pairs, batch_size=32, show_progress_bar=False)))
secs = time.time() - t0
n_pairs = sum(len(v) for v in ce_score.values())
print(f"cross-encoder scored {n_pairs} pairs in {secs:.0f}s ({secs / n_pairs * 1000:.1f} ms/pair on CPU)")


def reranked(q, depth):
    head = sorted(first[q][:depth], key=lambda d: -ce_score[q][d])
    return (head + first[q][depth:])[:10]


dev_by_depth = {d: float(np.mean([ndcg_at_k(reranked(q, d), gold[q], 10) for q in dev]))
                for d in (10, 20, 30, 50)}
depth = max(dev_by_depth, key=dev_by_depth.get)
print("dev nDCG@10 by rerank depth:", {k: round(v, 4) for k, v in dev_by_depth.items()}, "-> chosen:", depth)

bm25_run = {q: [d for d, _ in bm25.search(bench.queries[q], k=10)] for q in test}
fusion_run = {q: first[q][:10] for q in test}
ce_run = {q: reranked(q, depth) for q in test}
g = {q: gold[q] for q in test}
res = {"bm25": evaluate(bm25_run, g), "fusion_tiled": evaluate(fusion_run, g), "cross_encoder": evaluate(ce_run, g)}
pq = lambda run: [ndcg_at_k(run[q], gold[q], 10) for q in test]  # noqa: E731
sig = {"cross_encoder vs fusion_tiled": paired_bootstrap(pq(fusion_run), pq(ce_run)),
       "cross_encoder vs bm25": paired_bootstrap(pq(bm25_run), pq(ce_run))}

print(f"\nTEST (n={len(test)})                nDCG@10 [95% CI]          MRR@10  Recall@10")
for k, r in res.items():
    n = r["ndcg@10"]
    print(f"  {k:<22} {n['mean']:.4f} [{n['lo']:.3f},{n['hi']:.3f}]   {r['mrr@10']['mean']:.4f}  {r['recall@10']['mean']:.4f}")
for k, v in sig.items():
    print(describe(k.split(" vs ")[1], k.split(" vs ")[0], v))

(ROOT / "results" / "cross_encoder.json").write_text(json.dumps({
    "tag": "cross_encoder",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "protocol": {"model": CE_MODEL, "first_stage": "BM25 + tiled SigLIP fusion", "alpha_bm25": ALPHA,
                 "depth_selected_on": "dev", "dev_ndcg@10_by_depth": dev_by_depth, "chosen_depth": depth,
                 "max_length_tokens": 512, "page_text": "provided markdown",
                 "ms_per_pair_cpu": round(secs / n_pairs * 1000, 2)},
    "metrics": res, "significance": sig,
}, indent=2))
print("\nsaved -> results/cross_encoder.json")
