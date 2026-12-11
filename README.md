# ContextFuse

**Local-first multimodal retrieval over personal visual memory — screenshots, slides, documents.**

Search your own images in natural language. ContextFuse combines a vision-language
transformer, OCR, and lexical retrieval, then reranks with a network trained on
preference pairs. Everything runs on your machine; no image or embedding leaves it.

Three models are trained here: a **433-parameter RankNet reranker** that learns how to
combine retrieval signals, an **8.3M-parameter CNN→BiLSTM→CTC word recognizer**
evaluated against a production OCR engine, and a **LoRA fine-tune of SigLIP 2** that
improves Flickr30k Recall@1 from 0.738 to 0.800 while training 0.157% of parameters.

```
$ python scripts/search.py "postgres connection refused"

  1. IMG_3467.PNG
     score 0.844   visual 0.61   text 1.00
     why: exact text match: 'postgres', 'connection'  |  source: screenshot  |  2026-03-19
     text: FATAL: password authentication failed for user "postgres"
```

---

## Results

Measured on **107 held-out queries** from ViDoRe V3 Computer Science (1,360 document
pages, graded relevance). Intervals are 95% percentile bootstrap over queries.

**Text source.** BM25 here searches the page text the benchmark ships with each page
(publisher-extracted markdown), so every number that uses BM25 is a **perfect-OCR upper
bound**. In the app, text comes from Apple Vision OCR on your own images; measuring the
gap on the benchmark is the next experiment.

| Configuration | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| SigLIP 2 only, whole page (dense) | 0.078 `[0.049, 0.112]` | 0.070 | 0.168 |
| **SigLIP 2 only, best of 2×3 tiles** | **0.334** `[0.278, 0.393]` | 0.377 | 0.478 |
| BM25 over page text | 0.630 `[0.576, 0.685]` | 0.633 | 0.803 |
| Fixed-α fusion, whole page | 0.637 `[0.584, 0.691]` | 0.640 | 0.817 |
| Learned reranker, whole page | 0.640 `[0.587, 0.693]` | 0.643 | 0.807 |
| **Fixed-α fusion, tiled** | **0.649** `[0.595, 0.705]` | 0.651 | **0.833** |
| Learned reranker, tiled | 0.646 `[0.590, 0.699]` | 0.663 | 0.812 |
| Cross-encoder (MS MARCO MiniLM) over tiled fusion | 0.633 `[0.577, 0.688]` | 0.651 | 0.791 |

**Tiling vs whole page (dense only): +0.256 nDCG@10, 95% CI [+0.201, +0.314], p < 0.001**
(71 queries better, 6 worse). **Tiled fusion vs BM25: +0.019, CI [+0.003, +0.034], p = 0.016**,
twice the learned reranker's whole-page gain. Paired bootstrap, 10,000 resamples.

Once the visual signal was fixed, a single tuned weight matched the learned reranker
(reranker − fusion: −0.003, p = 0.69), so the simpler model is the recommendation. A
zero-shot web-search cross-encoder did not help (−0.016 vs tiled fusion, p = 0.30) and costs
58 ms per page on a CPU: reported as a negative result.

### Six languages

The 213 information needs are also asked in French, German, Italian, Portuguese and
Spanish against the same English pages (`scripts/run_multilingual.py`, test n = 107 per
language). BM25 collapses outside English (0.630 → 0.125–0.288), because a French query
shares few words with an English page.

| | BM25 | Tiled dense | Fusion, one pooled α | Fusion, per-language α (dev) | Fusion, **adaptive α (untuned)** |
|---|---:|---:|---:|---:|---:|
| All 642 test queries | 0.276 | 0.180 | 0.304 | **0.329** | 0.304 |

The app's adaptive weighting (`adaptive.py`), with **no tuning at all**, beats BM25 by
**+0.028, CI [+0.019, +0.037], p < 0.001** across all six languages, significantly in four of
them and never significantly worse in any. A per-language weight tuned on dev does better
still (+0.053, CI [+0.037, +0.069]), at the cost of needing the query's language. German is an open question:
the tiled dense retriever scores only 0.039 there, against 0.15–0.20 in the other non-English
languages.

### Two findings worth the report

**Lexical retrieval beats whole-page visual retrieval by 8.1× on document images.**
Pages are rendered at 1700×2200; SigLIP 2 ingests 224×224. Body text does not
survive that reduction, so the encoder matches page *layout* rather than page
*content*. Mean pairwise cosine between page embeddings is **0.795** — it can
barely tell the pages apart. This is the measured reason the architecture keeps
OCR and lexical search rather than replacing them with a vision model.

**Tiling fixes most of it.** Cutting each page into a 2×3 grid of overlapping tiles and
scoring a page by its best tile (`tiling.py`) raises dense nDCG@10 from 0.078 to 0.334
(4.3×) and lowers the mean pairwise cosine to 0.676. The app indexes your images the same
way: 2×3 for portrait, 3×2 for landscape, whole image kept as one view, so photos and
diagrams are never judged by fragments alone.

**Adapter fine-tuning on frozen embeddings did not work, across ~40 configurations
on two datasets.** Degradation was invariant to a 30× learning-rate range and to a
1000× difference in training-set size, which localises the cause to the objective
rather than to optimisation or data volume. Reported as a negative result; changing
the encoder itself remains untested.

### Fine-tuning: LoRA on SigLIP 2

Low-rank adaptation of the vision and text towers' query and value projections
(rank 8, α = 16), implemented from the paper in `src/contextfuse/lora.py`. Trained on
29,783 Flickr30k images for two epochs — 47 minutes on an Apple M-series GPU.

| | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| SigLIP 2 zero-shot | 0.7380 | 0.9130 | 0.9500 |
| **+ LoRA (ours)** | **0.8002** | **0.9486** | **0.9738** |
| | **+8.4%** | **+3.9%** | **+2.5%** |

**589,824 trainable parameters of 375,777,794 — 0.157%.** Because `B` is initialised to
zero, the adapted model is numerically identical to zero-shot before training, so the
pre-training measurement reproduces the published baseline exactly and any change is
attributable to learning. Adapter weights are a few MB, not 1.5 GB, and fold back into
the base weights at inference for zero added latency.

**This worked only after diagnosing why the previous attempt failed.**

An earlier approach — training a residual adapter on *frozen* embeddings — degraded
retrieval across ~40 configurations on two datasets, and the degradation was invariant
to a 30× learning-rate range and a 1000× difference in training-set size. That ruled
out optimisation and data volume and pointed at the objective. The cause was the
contrastive loss being initialised at the SigLIP paper's published defaults
(temperature 10, bias −10) rather than the pretrained model's own converged values
(**temperature 112.67, bias −16.77**) — an 11× mismatch, which made the optimiser
distort a well-conditioned representation to compensate for a mis-set scalar. Stage 2
initialises the loss from the model's own parameters and changes the encoder itself
rather than a head on top of it.

The negative result and its diagnosis are reported alongside the positive one.

---

### OCR: a CRNN trained from scratch

CNN → BiLSTM → CTC, 8.3M parameters, trained on a 162,517-image MJSynth subset for
six epochs (33 min on an Apple M-series GPU) and evaluated on the IIIT 5K-Word test
split. **Training and test come from different datasets** — synthetic renderings
versus real photographs — so no test image can appear in training, and the reported
error includes that domain shift.

| System | CER | WER | Word acc. | ms/image | Empty output |
|---|---:|---:|---:|---:|---:|
| CRNN · greedy | 0.1261 | 0.3140 | 68.6% | **0.8** | **0.1%** |
| CRNN · beam (w=10) | 0.1257 | 0.3127 | 68.7% | 5.3 | 0.1% |
| Apple Vision | **0.1032** | **0.1903** | **81.0%** | 19.2 | 9.8% |

**Apple Vision is more accurate; the CRNN is 24× faster and never returns nothing.**
Apple Vision is a full-page engine — it detects text, then reads it — and on
pre-cropped low-resolution words its detection stage returns empty on 9.8% of images.
The CRNN has no detector and assumes the crop is the word, which on this benchmark is
true: it predicted something for every image and was correct on 224 where Apple Vision
returned nothing. The systems are complementary rather than ordered.

*Beam search over greedy changed 49 of 3,000 predictions and improved CER by 0.0004.
Greedy finds the most likely alignment; beam search sums over alignments to find the
most likely word. Those coincide when the model is confident, which it mostly is.*

**Error analysis: the training lexicon, not the architecture.**

| | letters only | with digits | gap |
|---|---:|---:|---:|
| CRNN | 72.3% | 32.0% | **−40.3** |
| Apple Vision | 81.7% | 73.8% | −7.9 |

The ten most frequent character substitutions are dominated by digits read as the
letters they resemble: `0→o` (47), `4→a` (25), `5→s` (11), `1→i` (11), `8→b` (9).
MJSynth is rendered from a ~90,000-word English lexicon and contains almost no
numerals, so the network learned a strong alphabetic prior. Apple Vision, which does
not share that training distribution, loses only 7.9 points on the identical images —
the control that isolates the cause. **The remedy is training data, not a different
network.**

**Why the deployed system uses Apple Vision instead.** IIIT-5K supplies pre-cropped
words; real screenshots do not. Something must first find *where* the text is, and the
CRNN has no detection stage, so it cannot process a screenshot end to end at any
accuracy. It is a component study and a research baseline, and is reported as one.

---

## Architecture

```
                    ┌─ OCR (Apple Vision) ──→ BM25 inverted index ──┐
  image files ──────┤                                                ├──→ candidates
                    └─ SigLIP 2 (ViT-B/16) ──→ 768-d unit vectors ──┘      (top-100
                       whole image + 2×3 / 3×2 tiles, best view wins
                                                                            from each)
                                                        │
                                                        ▼
        app: min-max fusion, weight α chosen per query from term rarity (adaptive.py)
        benchmark: also 17 within-query features → RankNet reranker (433 params)
                                                        │
                                                        ▼
                        ranked results + per-signal explanation + dedup
```

Embeddings are L2-normalised at write time, so cosine similarity reduces to a dot
product and search is a single matrix multiply. At N = 1,360 an approximate index
would add complexity no measurement justifies — exact search runs at **p95 = 0.045 ms**.

---

## Quickstart

```bash
git clone <this repo> && cd contextfuse
./scripts/setup.sh                  # venv, deps, prints GPU availability
source .venv/bin/activate

# index your own images
pip install ocrmac pillow-heif      # Apple Vision OCR + HEIC support (macOS)
python scripts/build_personal_index.py ~/Pictures/Screenshots

# search from the CLI
python scripts/search.py "the slide about CNNs"

# or the web UI
./run_ui.sh                         # http://127.0.0.1:8000
```

Reproduce the benchmark results:

```bash
python scripts/fetch_datasets.py    # downloads + verifies, fails loudly
python scripts/run_baseline.py      # config B — SigLIP only
python scripts/run_bm25.py          # config A — BM25 over OCR
python scripts/run_hybrid.py        # config D — fusion, α tuned on dev
python scripts/train_reranker.py    # config F — learned reranker + ablation

# week-1 experiments
python scripts/embed_pages.py --mode full            # whole-page vectors (resumable)
python scripts/embed_pages.py --mode tiles --grid 2x3
python scripts/run_tiled.py                          # tiling vs whole page, + fusion
CF_DENSE=tiles2x3 python scripts/train_reranker.py   # reranker on the tiled signal
python scripts/run_cross_encoder.py                  # pre-trained text reranker
python scripts/run_multilingual.py                   # 6 languages, adaptive α
```

Train and evaluate the OCR network:

```bash
python scripts/prepare_mjsynth.py --target 200000   # documented, hash-selected subset
python scripts/train_crnn.py --epochs 6             # ~33 min on an M-series GPU
python scripts/compare_ocr.py                       # CRNN vs Apple Vision on IIIT-5K
```

Fine-tune the vision-language encoder:

```bash
python scripts/prepare_flickr30k.py                 # leakage-checked download
python scripts/train_lora.py --epochs 2             # ~47 min on an M-series GPU
```

Every script writes a JSON record to `results/` including model version, device,
seed, git SHA and platform.

---

## Evaluation protocol

The benchmark has a property that is easy to miss and invalidates naive splits.

**Its 1,290 queries are 213 information needs translated into six languages**, and
the six share identical relevance judgements. Splitting by query row puts a question
in training and its French translation in test. All splits here are **by information
need**, and significance tests bootstrap over needs rather than query rows — treating
six translations as six independent observations would make confidence intervals
about √6 too narrow.

Other protocol commitments:

- **Selection never touches test.** Fusion weight α tuned on dev; reranker
  hyperparameters and feature subset chosen by 5-fold cross-validation over dev.
- **Cross-validation replaced a single validation split** that proved too small to
  measure with — 26 queries ranked a configuration first that scored *below* the
  untrained baseline on test, and validation/test correlation across 36
  configurations was near zero.
- **A test-set improvement was found and rejected.** Feature ablation showed
  removing rank features raised test nDCG@10 to 0.648. Cross-validation on dev did
  not support it, so the full feature set was kept and 0.640 stands.
- **Judgement incompleteness is stated.** ViDoRe judges a median of 4 pages per
  query out of 1,360; unjudged pages are scored irrelevant. Recall is recall over
  *known* relevant pages.

---

## Layout

```
src/contextfuse/
  embed.py        SigLIP 2 encoder, L2 normalisation, batched inference
  lexical.py      BM25 from the formula + inverted index
  fusion.py       score normalisation, weighted fusion, RRF
  adaptive.py     per-query fusion weight from corpus IDF statistics
  features.py     17 within-query learning-to-rank features
  reranker.py     RankNet pairwise objective
  losses.py       SigLIP sigmoid contrastive loss; CLIP InfoNCE for comparison
  adapter.py      residual bottleneck adapter (identity at initialisation)
  lora.py         low-rank adaptation, implemented from Hu et al. (2021)
  metrics.py      Recall@k, P@k, MRR, nDCG@k, bootstrap CIs
  stats.py        paired bootstrap significance testing
  crnn.py         CNN -> BiLSTM word recognizer (Shi et al. 2015)
  ctc.py          alphabet, greedy + prefix beam search, CER/WER
  textdata.py     MJSynth / IIIT-5K loaders, CTC collation
  ocr.py          Apple Vision / Tesseract with explicit fallback
  ingest.py       scanning, perceptual dedup, privacy filtering
  tiling.py       grid tiles + max-sim, so the 224-px encoder can read text
  api.py          FastAPI service
scripts/          one runnable experiment or utility each
tests/            54 tests — metrics, losses, LoRA, ingest, tiling, adaptive weighting, stats
```

~5,200 lines of Python.

---

## Design notes

**Why SigLIP 2 over CLIP.** Its sigmoid objective treats each image-text pair as an
independent binary decision rather than a softmax over the batch, so it does not
depend on very large batches — which matters on a single laptop. It is also
multilingual, which the benchmark's six languages require.

**Why normalise embeddings.** Cosine already divides by the norms, so pre-normalising
is mathematically redundant — but it turns cosine into a plain dot product (one
matmul over the corpus), prevents high-magnitude vectors from scoring well against
everything, and bounds scores to [-1, 1] so they can be fused with BM25 at all.

**Why scores cannot simply be added.** BM25 is unbounded and scales with query
length and term rarity; cosine here clusters tightly around 0.11. Summing them makes
the dense term arithmetically invisible. Both are min-max normalised within each
query before fusion.

**Why a pairwise loss for reranking.** Ranking depends only on order. A model scoring
every relevant document 0.51 and every irrelevant one 0.49 is a poor classifier and a
perfect ranker, so pointwise classification optimises the wrong objective. RankNet's
loss depends only on score *differences*, formed within a query.

**Why CTC rather than character segmentation.** A word image contains an unknown
number of characters at unknown positions. Segmenting first is as hard as reading.
CTC removes segmentation: the CNN's later pooling layers use stride (2,1) so the
feature map keeps its width, that map is read as a sequence of 26 frames, and CTC
sums the probability of every frame-to-character alignment that collapses to the
target word. The blank symbol is what allows repeated letters — without it "hello"
would collapse to "helo".

**Why LoRA rather than full fine-tuning.** A full fine-tune of a 375M-parameter model
means holding the weights, their gradients and two Adam moment buffers — roughly 4× the
model in memory — and it overfits immediately on a small dataset. LoRA learns two thin
matrices whose product is added to each frozen weight: `W' = W + (α/r)·BA`, costing
`r(d+k)` parameters instead of `d·k`. For one 768×768 projection at rank 8 that is
12,288 instead of 589,824 — 48× fewer. `B` starts at zero so training begins from the
pretrained function exactly, and `α/r` scaling keeps the update magnitude independent
of the rank so changing `r` does not force every other hyperparameter to be retuned.

**Why per-query adaptive fusion.** A fixed weight cannot serve both `"vellore"` — a
rare term appearing verbatim in four images — and `"logical reasoning question"`,
which describes what a picture looks like. The weight is set from the document
frequency of the rarest query term that actually occurs in the corpus, so
corpus-common words like "question" in a folder of Q&A screenshots are discounted
the same way stopwords are.

---

## Limitations

- All 1,360 benchmark pages come from two OpenStax textbooks rendered identically.
  Results may not transfer to visually heterogeneous corpora.
- Gains over BM25 are small (+0.0094 reranker, +0.019 tiled fusion); about half of the
  queries are unchanged.
- The learned reranker is a benchmark result; the app uses adaptive fusion.
- All BM25 numbers use the benchmark's provided page text (perfect-OCR upper bound).
- 630 of the benchmark's 1,290 queries are machine-generated. BM25 scored *higher*
  on human queries (0.671 vs 0.579), so there is no evidence of leakage — but the
  provenance is disclosed.
- The reranker reorders only what BM25 and dense retrieval already found; its recall
  ceiling is theirs.

## Data

| Dataset | Use | Licence |
|---|---|---|
| [ViDoRe V3 Computer Science](https://huggingface.co/datasets/vidore/vidore_v3_computer_science) | retrieval benchmark | CC BY 4.0 |
| [IIIT 5K-Word](https://cvit.iiit.ac.in/research/projects/cvit-projects/the-iiit-5k-word-dataset) | OCR evaluation | none stated; citation requested |
| [MJSynth](https://www.robots.ox.ac.uk/~vgg/data/text/) | OCR training | see source |
| [Flickr30k](https://huggingface.co/datasets/lmms-lab/flickr30k) | fine-tuning experiments | see source |

No dataset or personal image is committed to this repository.
Model: [`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224) (Apache-2.0).
