"""Tiling: grid choice, tile geometry and max-sim aggregation."""
import numpy as np
from PIL import Image

from contextfuse.tiling import grid_for, max_by_owner, tiles_of


def test_grid_follows_orientation_and_skips_small_images():
    assert grid_for(1700, 2200) == (2, 3)      # portrait page
    assert grid_for(2880, 1800) == (3, 2)      # landscape screenshot
    assert grid_for(400, 300) == (1, 1)        # too small to gain anything


def test_tiles_cover_the_image_with_overlap():
    img = Image.new("RGB", (1000, 1500))
    ts = tiles_of(img, 2, 3)
    assert len(ts) == 6
    assert all(t.size[0] > 500 and t.size[1] > 500 for t in ts)   # 10% overlap makes each tile larger than 1/n
    assert tiles_of(img, 1, 1) == []


def test_max_by_owner_takes_each_images_best_tile():
    scores = np.array([0.1, 0.5, 0.3, 0.9, 0.2])
    owner = np.array([0, 0, 0, 2, 2])
    best = max_by_owner(scores, owner, 3)
    assert best[0] == 0.5 and best[2] == 0.9 and best[1] == -np.inf   # image 1 has no tiles
