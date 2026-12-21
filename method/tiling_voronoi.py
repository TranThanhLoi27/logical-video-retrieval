"""Aspect-Aware Multi-Tile Extraction & Voronoi Ownership Partition (0% crop, >=22% overlap)."""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
from PIL import Image


def compute_num_tiles(
    width: int,
    height: int,
    single_thresh: float = 1.15,
    min_overlap: float = 0.220,
) -> int:
    """Compute N_tile ensuring >= 22.0% overlap along the long axis."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid dimensions: {width}x{height}")
    r = max(width / height, height / width)
    if r <= single_thresh:
        return 1
    return int(math.ceil((r - min_overlap) / (1.0 - min_overlap)))


def extract_tiles(
    image: Image.Image,
    tile_size: int = 224,
    single_thresh: float = 1.15,
    min_overlap: float = 0.220,
) -> Tuple[List[Image.Image], List[Tuple[float, float]]]:
    """
    Extract N_tile isotropic square windows covering 100% of the frame,
    returning resized (tile_size x tile_size) PIL images and normalized tile centers (cx, cy).
    """
    w, h = image.size
    n_tile = compute_num_tiles(w, h, single_thresh, min_overlap)
    if n_tile == 1:
        resized = image.resize((tile_size, tile_size), Image.BICUBIC)
        return [resized], [(0.5, 0.5)]

    tiles: List[Image.Image] = []
    centers: List[Tuple[float, float]] = []

    if w >= h:
        # Horizontal tiling with square windows of size h x h
        step = (w - h) / (n_tile - 1)
        for i in range(n_tile):
            x0 = int(round(i * step))
            x1 = x0 + h
            if x1 > w:
                x1 = w
                x0 = w - h
            crop = image.crop((x0, 0, x1, h)).resize((tile_size, tile_size), Image.BICUBIC)
            tiles.append(crop)
            centers.append(((x0 + h / 2.0) / w, 0.5))
    else:
        # Vertical tiling for portrait video (e.g., 9:16) with square windows of size w x w
        step = (h - w) / (n_tile - 1)
        for i in range(n_tile):
            y0 = int(round(i * step))
            y1 = y0 + w
            if y1 > h:
                y1 = h
                y0 = h - w
            crop = image.crop((0, y0, w, y1)).resize((tile_size, tile_size), Image.BICUBIC)
            tiles.append(crop)
            centers.append((0.5, (y0 + w / 2.0) / h))

    return tiles, centers


def compute_voronoi_mask(
    width: int,
    height: int,
    centers: List[Tuple[float, float]],
    grid_size: int = 14,
) -> np.ndarray:
    """
    Compute exact non-overlapping Voronoi ownership mask of shape (N_tile, grid_size, grid_size).
    Each patch belongs exclusively to the tile whose physical center is closest.
    """
    n_tile = len(centers)
    if n_tile == 1:
        return np.ones((1, grid_size, grid_size), dtype=bool)

    mask = np.zeros((n_tile, grid_size, grid_size), dtype=bool)
    centers_arr = np.asarray(centers, dtype=np.float64)  # (N_tile, 2)

    if width >= height:
        win_norm = height / width
        starts = [c[0] - win_norm / 2.0 for c in centers]
        for u in range(n_tile):
            for c_idx in range(grid_size):
                px = starts[u] + win_norm * ((c_idx + 0.5) / grid_size)
                dists = np.abs(centers_arr[:, 0] - px)
                owner = int(np.argmin(dists))
                if owner == u:
                    mask[u, :, c_idx] = True
    else:
        win_norm = width / height
        starts = [c[1] - win_norm / 2.0 for c in centers]
        for u in range(n_tile):
            for r_idx in range(grid_size):
                py = starts[u] + win_norm * ((r_idx + 0.5) / grid_size)
                dists = np.abs(centers_arr[:, 1] - py)
                owner = int(np.argmin(dists))
                if owner == u:
                    mask[u, r_idx, :] = True

    return mask
