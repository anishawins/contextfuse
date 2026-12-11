#!/usr/bin/env python3
"""
Multilingual evaluation: the same 213 information needs asked in 6 languages.

The pages are English. A French query shares few exact words with an English
page, so BM25 should collapse outside English, while SigLIP 2 - trained on
multilingual text - should hold up. This is where the vision/semantic side of
the hybrid has to earn its place.

Protocol: split by INFORMATION NEED (identical dev/test needs for all
languages); the dense variant and the fusion weight are tuned on dev
(all languages pooled); everything is reported on test, per language.

    python scripts/run_multilingual.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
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
from contextfuse.adaptive import decide_alpha               # noqa: E402
from contextfuse.metrics import ndcg_at_k                   # noqa: E402
from contextfuse.splits import dev_or_test                  # noqa: E402
from contextfuse.stats import paired_bootstrap              # noqa: E402

CAND = 100
EMB = ROOT / "data" / "embeddings"
ck = DEFAULT_CKPT.split("/")[-1]

bench = load_vidore_cs(None)                    # all 1,290 queries
qids = sorted(bench.queries)
split = {q: dev_or_test(bench.need_of[q]) for q in qids}
langs = sorted(set(bench.languages.values()))
gold = bench.qrels

full = np.load(EMB / f"pages__{ck}__full.npz")
tiles = np.load(EMB / f"pages__{ck}__tiles2x3.npz")
ids = [int(i) for i in full["ids"]]
per = int(tiles["per_page"])

q_emb = SigLIPEncoder().encode_texts([bench.queries[q] for q in qids])
dense = {"full_page": q_emb @ full["emb"].T,
         "max_tile": (q_emb @ tiles["emb"].T).reshape(len(qids), len(ids), per).max(axis=2)}
qi = {q: i for i, q in enumerate(qids)}

bm25 = BM25(bench.images["markdown"], ids)
lex = {q: dict(bm25.search(bench.queries[q], k=CAND)) for q in qids}
lex_run = {q: [d for d, _ in sorted(lex[q].items(), key=lambda kv: -kv[1])[:10]] for q in qids}


def cands(S, q):
    top = np.argsort(-S[qi[q]])[:CAND]
    return {ids[j]: float(S[qi[q], j]) for j in top}


dense_c = {name: {q: cands(S, q) for q in qids} for name, S in dense.items()}
dense_run = {name: {q: sorted(c[q], key=c[q].get, reverse=True)[:10] for q in qids}
             for name, c in dense_c.items()}

# fusion weight per dense variant, tuned on DEV (all languages pooled)
dev = [q for q in qids if split[q] == "dev"]
alpha = {}
for name in dense:
    best = max(np.round(np.arange(0, 1.01, 0.05), 2), key=lambda a: np.mean(
        [ndcg_at_k(weighted_fusion([lex[q], dense_c[name][q]], [a, 1 - a]), gold[q], 10) for q in dev]))
    alpha[name] = float(best)
fused_run = {name: {q: weighted_fusion([lex[q], dense_c[name][q]], [alpha[name], 1 - alpha[name]])
                    for q in qids} for name in dense}
print("fusion alpha (BM25 weight) tuned on dev:", alpha)

# per-language alpha, still tuned on DEV only (one weight per language)
alpha_lang = {}
for lang in langs:
    dl = [q for q in dev if bench.languages[q] == lang]
    alpha_lang[lang] = float(max(np.round(np.arange(0, 1.01, 0.05), 2), key=lambda a: np.mean(
        [ndcg_at_k(weighted_fusion([lex[q], dense_c["max_tile"][q]], [a, 1 - a]), gold[q], 10) for q in dl])))
lang_run = {q: weighted_fusion([lex[q], dense_c["max_tile"][q]],
                               [alpha_lang[bench.languages[q]], 1 - alpha_lang[bench.languages[q]]]) for q in qids}
print("per-language alpha tuned on dev:", alpha_lang)

# adaptive alpha: the app's heuristic (adaptive.py), NO tuning at all
adapt_alpha = {q: decide_alpha(bench.queries[q], bm25).alpha for q in qids}
adapt_run = {q: weighted_fusion([lex[q], dense_c["max_tile"][q]], [adapt_alpha[q], 1 - adapt_alpha[q]]) for q in qids}

systems = {"bm25": lex_run, "dense_full_page": dense_run["full_page"], "dense_max_tile": dense_run["max_tile"],
           "fusion_full_page": fused_run["full_page"], "fusion_max_tile": fused_run["max_tile"],
           "fusion_tile_per_lang_alpha": lang_run, "fusion_tile_adaptive_alpha": adapt_run}

out = {}
short = {"bm25": "BM25", "dense_full_page": "dense", "dense_max_tile": "tiles", "fusion_full_page": "fuse", "fusion_max_tile": "fuse+tile", "fusion_tile_per_lang_alpha": "lang-a", "fusion_tile_adaptive_alpha": "adapt-a"}
print(f"\nTEST nDCG@10 by language  " + "".join(f"{short[s]:>10}" for s in systems))
for lang in langs:
    qs = [q for q in qids if split[q] == "test" and bench.languages[q] == lang]
    out[lang] = {"n": len(qs)}
    for s, run in systems.items():
        vals = [ndcg_at_k(run[q], gold[q], 10) for q in qs]
        out[lang][s] = {"ndcg@10": round(float(np.mean(vals)), 4)}
    out[lang]["fusion_max_tile_vs_bm25"] = paired_bootstrap(
        [ndcg_at_k(lex_run[q], gold[q], 10) for q in qs],
        [ndcg_at_k(fused_run["max_tile"][q], gold[q], 10) for q in qs])
    out[lang]["adaptive_vs_bm25"] = paired_bootstrap(
        [ndcg_at_k(lex_run[q], gold[q], 10) for q in qs], [ndcg_at_k(adapt_run[q], gold[q], 10) for q in qs])
    out[lang]["mean_adaptive_alpha"] = round(float(np.mean([adapt_alpha[q] for q in qs])), 3)
    print(f"  {lang:<11} n={len(qs):<4}" + "".join(f"{out[lang][s]['ndcg@10']:>10.4f}" for s in systems))
allq = [q for q in qids if split[q] == "test"]
out["all_languages"] = {s: round(float(np.mean([ndcg_at_k(run[q], gold[q], 10) for q in allq])), 4) for s, run in systems.items()}
out["all_languages"]["adaptive_vs_bm25"] = paired_bootstrap([ndcg_at_k(lex_run[q], gold[q], 10) for q in allq],
                                                            [ndcg_at_k(adapt_run[q], gold[q], 10) for q in allq])
out["all_languages"]["per_lang_alpha_vs_bm25"] = paired_bootstrap([ndcg_at_k(lex_run[q], gold[q], 10) for q in allq],
                                                                  [ndcg_at_k(lang_run[q], gold[q], 10) for q in allq])
print(f"  {'ALL (642)':<16}" + "".join(f"{out['all_languages'][s]:>10.4f}" for s in systems))

print("\nADAPTIVE alpha (no tuning) vs BM25, paired, per language:")
for lang in langs + ["all_languages"]:
    r = out[lang]["adaptive_vs_bm25"]
    print(f"  {lang:<12} {r['mean_diff']:+.4f}  CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  p={r['p_value']:.4f}  "
          f"{'ESTABLISHED' if r['significant'] else 'not established'}")

(ROOT / "results" / "multilingual.json").write_text(json.dumps({
    "tag": "multilingual",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "protocol": {"split": "by information need (same needs for every language)",
                 "alpha_tuned_on": "dev, all languages pooled", "fusion_alpha_bm25": alpha, "per_language_alpha": alpha_lang,
                 "adaptive_alpha": "contextfuse.adaptive.decide_alpha, untuned",
                 "candidates_per_retriever": CAND, "page_text": "provided English markdown"},
    "test_by_language": out,
}, indent=2))
print("\nsaved -> results/multilingual.json")
