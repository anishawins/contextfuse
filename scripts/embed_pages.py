#!/usr/bin/env python3
"""
Embed ViDoRe pages with SigLIP 2 - full pages and/or tiles - with RESUMABLE caching.

    python scripts/embed_pages.py --mode full            # 1 vector per page
    python scripts/embed_pages.py --mode tiles --grid 2x3  # 6 tiles per page
    python scripts/embed_pages.py ... --max-minutes 9    # stop cleanly, re-run to continue

WHY TILES: SigLIP 2 sees 224x224 pixels. A 1700x2200 page shrunk to that size
loses all body text, so the encoder matches layout, not content (mean pairwise
page cosine 0.795). Cutting the page into a grid of tiles and embedding each
tile keeps ~3x more pixels per unit of text. A page is then scored by its
BEST-matching tile (max-sim), because a query is usually about one region of
the page, not the whole page.

Tiles overlap by 10% so a line of text cut by a tile border still appears
whole in a neighbouring tile.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _venv_check import require_venv  # noqa: E402
require_venv()

from contextfuse.data import load_vidore_cs          # noqa: E402
from contextfuse.embed import DEFAULT_CKPT, SigLIPEncoder  # noqa: E402
from contextfuse.tiling import tiles_of                    # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "tiles"], required=True)
    ap.add_argument("--grid", default="2x3", help="COLSxROWS, e.g. 2x3")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    cols, rows = (int(x) for x in a.grid.split("x"))
    per_page = 1 if a.mode == "full" else cols * rows
    tag = "full" if a.mode == "full" else f"tiles{cols}x{rows}"
    ck = a.ckpt.split("/")[-1]
    out_dir = ROOT / "data" / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / f"pages__{ck}__{tag}.partial.npz"
    final = out_dir / f"pages__{ck}__{tag}.npz"
    if final.exists():
        print(f"already done: {final}")
        return

    bench = load_vidore_cs("english")
    ids = bench.corpus_ids
    done_emb = np.zeros((0, 0), np.float32)
    start_page = 0
    if part.exists():
        z = np.load(part)
        done_emb, start_page = z["emb"], int(z["next_page"])
        print(f"resuming at page {start_page} ({len(done_emb)} vectors cached)")

    enc = SigLIPEncoder(a.ckpt)
    print(f"device={enc.device}  mode={tag}  vectors/page={per_page}")
    t0 = time.time()
    chunks = [done_emb] if done_emb.size else []
    page = start_page
    while page < len(ids):
        stop = min(page + a.batch_size, len(ids))
        imgs = [bench.images[i]["image"].convert("RGB") for i in range(page, stop)]
        batch = imgs if a.mode == "full" else [t for im in imgs for t in tiles_of(im, cols, rows)]
        chunks.append(enc.encode_images(batch, batch_size=a.batch_size).astype(np.float32))
        page = stop
        elapsed = (time.time() - t0) / 60
        if page % (a.batch_size * 5) == 0 or page == len(ids):
            print(f"  {page}/{len(ids)} pages  {elapsed:.1f} min", flush=True)
        if elapsed > a.max_minutes and page < len(ids):
            np.savez(part, emb=np.vstack(chunks), next_page=page)
            print(f"paused at page {page}; re-run to continue")
            return
    emb = np.vstack(chunks)
    assert len(emb) == len(ids) * per_page, (len(emb), len(ids), per_page)
    np.savez(final, emb=emb, ids=np.array(ids), per_page=per_page, grid=a.grid if a.mode == "tiles" else "1x1")
    if part.exists():
        part.unlink()
    print(f"saved {final}  shape={emb.shape}")


if __name__ == "__main__":
    main()
