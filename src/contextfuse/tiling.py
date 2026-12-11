"""
Tiling: give the vision model enough pixels to read.

SigLIP 2 sees every image at 224x224. A 1700x2200 page shrunk to that size
loses its body text, so the encoder matches layout instead of content
(mean pairwise page cosine 0.795; nDCG@10 0.078 on ViDoRe).

Cutting the image into a grid of overlapping tiles and embedding each tile
keeps several times more pixels per unit of text. An image is then scored by
MAX-SIM: its best-matching view, because a query is usually about ONE region
of a page or screenshot, not all of it.

Measured on ViDoRe (scripts/run_tiled.py, test n=107):
    whole page only           nDCG@10 0.078
    best tile (2x3 grid)      nDCG@10 0.334   (+0.256, p < 0.001)
    best of page AND tiles    nDCG@10 0.332   (what the app uses)

The app keeps the whole image as one of the views so photos and diagrams,
whose meaning is the whole picture, are never judged only by fragments.
"""
from __future__ import annotations

import numpy as np

OVERLAP = 0.10          # a line cut by a tile border still appears whole in a neighbour
MIN_SIDE_TO_TILE = 600  # below this, a tile would be smaller than the model's own input


def grid_for(width: int, height: int) -> tuple[int, int]:
    """(cols, rows). Portrait pages -> 2x3, landscape screenshots -> 3x2,
    small images -> 1x1 (no tiling: nothing to gain)."""
    if min(width, height) < MIN_SIDE_TO_TILE:
        return 1, 1
    return (2, 3) if height >= width else (3, 2)


def tiles_of(img, cols: int, rows: int, overlap: float = OVERLAP) -> list:
    """Cut a PIL image into cols x rows overlapping tiles, left->right, top->bottom."""
    if cols == rows == 1:
        return []
    w, h = img.size
    tw, th = w / cols, h / rows
    ox, oy = tw * overlap, th * overlap
    out = []
    for r in range(rows):
        for c in range(cols):
            box = (max(0, int(c * tw - ox)), max(0, int(r * th - oy)),
                   min(w, int((c + 1) * tw + ox)), min(h, int((r + 1) * th + oy)))
            out.append(img.crop(box))
    return out


def max_by_owner(scores: np.ndarray, owner: np.ndarray, n_owners: int) -> np.ndarray:
    """For tile scores and the image each tile belongs to, return each image's
    best tile score (-inf for images without tiles). Vectorised: one pass."""
    best = np.full(n_owners, -np.inf, dtype=np.float64)
    np.maximum.at(best, owner, scores)
    return best
