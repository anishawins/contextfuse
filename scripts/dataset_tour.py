#!/usr/bin/env python3
"""
Walk through every dataset in the project: rows, columns, types, splits,
sizes, and a real sample from each. Reads local copies and caches only.

    python scripts/dataset_tour.py              # everything
    python scripts/dataset_tour.py vidore       # one: vidore|iiit|mjsynth|flickr|personal
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _venv_check import require_venv            # noqa: E402
require_venv()

W = 76


def rule(t):
    print(f"\n{'=' * W}\n{t}\n{'=' * W}")


def sub(t):
    print(f"\n--- {t} " + "-" * max(0, W - 5 - len(t)))


def dir_mb(p: Path) -> float:
    if not p.exists():
        return 0.0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1_048_576


def stats(name, xs):
    xs = np.asarray(xs)
    if xs.size:
        print(f"  {name:<28} min {xs.min():<6} median {int(np.median(xs)):<6} "
              f"mean {xs.mean():<8.1f} max {xs.max()}")


def show_features(ds):
    for col, feat in ds.features.items():
        print(f"    {col:<28} {str(feat)[:44]}")


def short(v, n=90):
    s = repr(v)
    return s if len(s) <= n else s[:n] + "..."


# -------------------------------------------------------------- ViDoRe
def vidore():
    from datasets import load_dataset
    repo = "vidore/vidore_v3_computer_science"
    rule(f"1. ViDoRe V3 Computer Science   ({repo}, CC BY 4.0)")
    print("  Role: primary RETRIEVAL benchmark. Four tables, all split 'test'.")

    for cfg in ("corpus", "documents_metadata", "queries", "qrels"):
        ds = load_dataset(repo, cfg)["test"]
        sub(f"{cfg}: {len(ds):,} rows x {len(ds.column_names)} columns")
        show_features(ds)
        row = ds[0]
        print("  sample row 0:")
        for k, v in row.items():
            if k == "image":
                print(f"    {k:<28} <PIL image {v.size[0]}x{v.size[1]} {v.mode}>")
            else:
                print(f"    {k:<28} {short(v)}")

        if cfg == "corpus":
            sizes = Counter(ds[i]["image"].size for i in range(0, len(ds), 25))
            print(f"  image sizes (sampled 1 in 25): {dict(sizes)}")
            md = [len(t or "") for t in ds["markdown"]]
            stats("markdown chars per page", md)
            print(f"  pages with empty markdown     {sum(1 for x in md if x == 0)}")
            print(f"  pages per document            {dict(Counter(ds['doc_id']))}")
        if cfg == "queries":
            for col in ("language", "query_generator", "query_format", "source_type"):
                print(f"  {col:<28} {dict(Counter(ds[col]))}")
            qt = Counter(t for ts in ds["query_types"] for t in (ts or []))
            print(f"  {'query_types':<28} {dict(qt.most_common())}")
            stats("query length (chars)", [len(q) for q in ds["query"]])
        if cfg == "qrels":
            print(f"  {'score distribution':<28} {dict(sorted(Counter(ds['score']).items()))}")
            ct = Counter(t for ts in ds["content_type"] for t in (ts or []))
            print(f"  {'content_type':<28} {dict(ct.most_common())}")
            per_q = Counter(ds["query_id"])
            stats("relevant pages per query", list(per_q.values()))
            print(f"  pages relevant to >=1 query   {len(set(ds['corpus_id']))} of 1360")

    import os
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "datasets"
    print(f"\n  local HF datasets cache (all datasets): {dir_mb(cache):,.0f} MB")
    print("  structure note: 1290 queries = 215 english x 6 languages; 215 english = 213 distinct needs (2 asked twice);")
    print("  splits in this project are BY NEED (dev 108 / test 107 english).")


# -------------------------------------------------------------- IIIT-5K
def iiit():
    root = ROOT / "data/raw/IIIT5K"
    rule("2. IIIT 5K-Word   (CVIT, IIIT Hyderabad - no licence stated, citation requested)")
    print("  Role: OCR TEST set. Cropped real-world word images.")
    if not root.exists():
        print("  !! data/raw/IIIT5K missing - run scripts/fetch_datasets.py")
        return
    sub("files")
    for p in sorted(root.iterdir()):
        if p.is_dir():
            n = sum(1 for _ in p.glob("*.png"))
            print(f"    {p.name + '/':<24} {n:>5} images")
        else:
            print(f"    {p.name:<24} {p.stat().st_size/1024:>8.0f} KB")
    print(f"  total on disk: {dir_mb(root):.0f} MB")

    try:
        from scipy.io import loadmat
        from PIL import Image
        for split in ("train", "test"):
            d = loadmat(str(root / f"{split}data.mat"), squeeze_me=True,
                        struct_as_record=False)
            key = next(k for k in d if not k.startswith("__"))
            recs = d[key]
            sub(f"{split}data.mat: {len(recs)} records")
            print(f"  fields: {list(recs[0]._fieldnames)}")
            for r in recs[:4]:
                small = getattr(r, "smallLexi", [])
                print(f"    {str(r.ImgName):<22} GroundTruth={str(r.GroundTruth)!r:<14} "
                      f"smallLexi={len(small)} words")
            labels = [str(r.GroundTruth) for r in recs]
            stats("label length", [len(x) for x in labels])
            dig = sum(any(c.isdigit() for c in x) for x in labels)
            print(f"  labels containing a digit     {dig} ({dig/len(labels):.1%})")
            ims = [Image.open(root / str(r.ImgName)).size for r in recs[:300]]
            stats("image width  (first 300)", [w for w, h in ims])
            stats("image height (first 300)", [h for w, h in ims])
    except Exception as exc:                                  # noqa: BLE001
        print(f"  [could not parse .mat: {type(exc).__name__}: {exc}]")
    lex = root / "lexicon.txt"
    if lex.exists():
        n = sum(1 for _ in lex.open(errors="ignore"))
        print(f"\n  lexicon.txt: {n:,} words (large lexicon, Weinman et al. 2009)")


# -------------------------------------------------------------- MJSynth
def mjsynth():
    rule("3. MJSynth / Synth90k   (Oxford VGG - synthetic word renderings)")
    print("  Role: OCR TRAINING data only. Never used for scoring.")
    arc = ROOT / "data/manifests/mjsynth_archive.json"
    if arc.exists():
        a = json.loads(arc.read_text())
        print(f"  archive: {a['path']}")
        print(f"  size   : {a['size_bytes']/1_073_741_824:.2f} GB   sha256 {a['sha256'][:16]}...")
        print("  layout : mnt/ramdisk/max/90kDICT32px/<dir>/<n>/<idx>_<WORD>_<lexidx>.jpg")
        print("           + annotation_train/val/test.txt, lexicon.txt, imlist.txt")
    man = ROOT / "data/manifests/mjsynth_subset.json"
    if not man.exists():
        print("  !! subset manifest missing")
        return
    m = json.loads(man.read_text())
    recs = m["records"]
    sub(f"extracted subset: {len(recs):,} images")
    print(f"  selection rule   : {m['rule']}  (deterministic, order-independent)")
    print(f"  official splits  : {dict(Counter(r['split'] for r in recs))}")
    print(f"  charset ({len(m['charset'])})    : {''.join(m['charset'])}")
    labs = [r["label"] for r in recs]
    stats("label length", [len(x) for x in labs])
    dig = sum(any(c.isdigit() for c in x) for x in labs)
    print(f"  labels containing a digit     {dig} ({dig/len(labs):.2%})  "
          f"<- why the CRNN is weak on digits")
    print("  sample records:")
    for r in recs[:5]:
        print(f"    {r['file']:<34} label={r['label']!r:<14} split={r['split']}")
    print(f"  subset on disk: {dir_mb(ROOT / 'data/raw/mjsynth_subset'):,.0f} MB")


# -------------------------------------------------------------- Flickr30k
def flickr():
    from contextfuse.hfcompat import load_any
    rule("4. Flickr30k   (image-caption pairs - LoRA fine-tuning)")
    for repo, role in (("nlphuji/flickr_1k_test_image_text_retrieval", "TEST (standard 1k split)"),
                       ("lmms-lab/flickr30k", "TRAIN POOL")):
        ds, how = load_any(repo, verbose=False)
        sub(f"{repo}: {len(ds):,} rows   [{role}]")
        show_features(ds)
        r = ds[0]
        caps = r["caption"] if isinstance(r["caption"], list) else [r["caption"]]
        print(f"  sample: {r.get('filename')}  image {r['image'].size}  "
              f"{len(caps)} captions")
        for c in caps[:3]:
            print(f"    - {c}")
        if repo.startswith("nlphuji"):
            test_files = set(ds["filename"])
        else:
            overlap = sum(1 for f in ds["filename"] if f in test_files)
            print(f"\n  test images also present in the pool: {overlap}  "
                  f"-> removed before training (leakage control)")
            print(f"  training pool after removal: {len(ds) - overlap:,} images, "
                  f"{(len(ds) - overlap) * 5:,} captions")
    z = ROOT / "data/flickr30k/manifest.json"
    if z.exists():
        print(f"\n  cached embedding manifest: {json.loads(z.read_text())}")


# -------------------------------------------------------------- personal
def personal():
    rule("5. Personal screenshots   (local only, never committed)")
    man = ROOT / "data/personal/manifest.json"
    rec = ROOT / "data/personal/records.json"
    if not man.exists():
        print("  !! no index - run scripts/build_personal_index.py <folder>")
        return
    m = json.loads(man.read_text())
    r = json.loads(rec.read_text())
    for k, v in m.items():
        print(f"  {k:<20} {v}")
    print(f"  record fields: {list(r[0].keys())}")
    stats("OCR chars per image", [len(x['ocr_text']) for x in r])
    print(f"  images with no text           {sum(1 for x in r if not x['ocr_text'].strip())}")
    print(f"  mean OCR confidence           "
          f"{np.mean([x['ocr_confidence'] for x in r if x['ocr_text']]):.3f}")
    print(f"  file types                    "
          f"{dict(Counter(Path(x['filename']).suffix.lower() for x in r))}")


SECTIONS = {"vidore": vidore, "iiit": iiit, "mjsynth": mjsynth,
            "flickr": flickr, "personal": personal}

if __name__ == "__main__":
    want = sys.argv[1:] or list(SECTIONS)
    for w in want:
        try:
            SECTIONS[w]()
        except Exception as exc:                              # noqa: BLE001
            print(f"\n  !! {w}: {type(exc).__name__}: {str(exc)[:200]}")
    print()
