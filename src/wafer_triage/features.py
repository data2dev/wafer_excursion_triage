"""Size- and rotation-invariant spatial features for wafer maps.

Every feature is computed in normalized wafer coordinates (radius 0 at the wafer
center, 1 at the outermost die), so maps of any grid size are comparable. Angular
features are sorted, so a pattern scores the same wherever it sits around the wafer.

Feature groups
--------------
global      fail ratio, log die count, clustering index
radial      fail density in 5 concentric bands; edge-to-interior contrast
angular     sorted fail density of 8 sectors in the outer band and the inner disk,
            plus their coefficient of variation (ring vs. arc)
cluster     shape of the largest failing cluster after a 3x3 median filter:
            area, centroid radius, eccentricity, solidity, elongation, extent,
            plus count and size of other clusters
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage import measure

RADIAL_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0001)
N_SECTORS = 8
OUTER_R = 0.75
EDGE_R = 0.9
_EIGHT = np.ones((3, 3), dtype=bool)


def _polar(die: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalized radius and angle for every cell, centered on the die region."""
    rows, cols = np.nonzero(die)
    cy = (rows.min() + rows.max()) / 2.0
    cx = (cols.min() + cols.max()) / 2.0
    ry = max((rows.max() - rows.min()) / 2.0, 0.5)
    rx = max((cols.max() - cols.min()) / 2.0, 0.5)
    yy, xx = np.indices(die.shape, dtype=float)
    dy = (yy - cy) / ry
    dx = (xx - cx) / rx
    return np.hypot(dx, dy), np.arctan2(dy, dx)


def _density(fail: np.ndarray, mask: np.ndarray) -> float:
    n = mask.sum()
    return float(fail[mask].mean()) if n else 0.0


def _sector_densities(fail, die, theta, ring_mask) -> np.ndarray:
    sector = ((theta + np.pi) / (2 * np.pi) * N_SECTORS).astype(int) % N_SECTORS
    out = np.zeros(N_SECTORS)
    for s in range(N_SECTORS):
        m = die & ring_mask & (sector == s)
        out[s] = _density(fail, m)
    return out


def _cv(x: np.ndarray) -> float:
    mean = x.mean()
    return float(x.std() / mean) if mean > 0 else 0.0


def wafer_features(wafer_map) -> dict[str, float]:
    """Compute the feature vector for one wafer map (0 = no die, 1 = pass, 2 = fail)."""
    m = np.asarray(wafer_map)
    die = m > 0
    fail = m == 2
    n_die = int(die.sum())
    f: dict[str, float] = {}
    if n_die == 0:
        return {name: 0.0 for name in FEATURE_NAMES}

    r, theta = _polar(die)
    n_fail = int(fail.sum())
    f["fail_ratio"] = n_fail / n_die
    f["log_dies"] = float(np.log10(n_die))

    # clustering index: share of failing dies with >= 3 failing 8-neighbors
    neigh = ndimage.convolve(fail.astype(np.uint8), _EIGHT.astype(np.uint8), mode="constant")
    neigh = neigh - fail  # exclude self
    f["cluster_index"] = float((neigh[fail] >= 3).mean()) if n_fail else 0.0

    # radial bands
    for i, (lo, hi) in enumerate(zip(RADIAL_EDGES[:-1], RADIAL_EDGES[1:], strict=True)):
        f[f"radial_{i}"] = _density(fail, die & (r >= lo) & (r < hi))
    edge = _density(fail, die & (r >= EDGE_R))
    interior = _density(fail, die & (r < OUTER_R))
    f["edge_density"] = edge
    f["edge_contrast"] = edge - interior

    # angular sectors (sorted -> rotation invariant)
    outer = np.sort(_sector_densities(fail, die, theta, r >= OUTER_R))[::-1]
    inner = np.sort(_sector_densities(fail, die, theta, r < OUTER_R))[::-1]
    for i, v in enumerate(outer):
        f[f"outer_sector_{i}"] = float(v)
    for i, v in enumerate(inner):
        f[f"inner_sector_{i}"] = float(v)
    f["outer_cv"] = _cv(outer)
    f["inner_cv"] = _cv(inner)

    # largest failing cluster after denoising
    smooth = ndimage.median_filter(fail.astype(np.uint8), size=3) & die
    labels = measure.label(smooth, connectivity=2)
    regions = sorted(measure.regionprops(labels), key=lambda p: p.area, reverse=True)
    f["n_clusters"] = float(len(regions))
    if regions:
        big = regions[0]
        cy, cx = big.centroid
        f["cl_area"] = big.area / n_die
        f["cl_radius"] = float(r[int(round(cy)), int(round(cx))])
        f["cl_eccentricity"] = float(big.eccentricity)
        f["cl_solidity"] = float(big.solidity)
        f["cl_extent"] = float(big.extent)
        major = big.axis_major_length
        f["cl_elongation"] = float(major / np.sqrt(big.area)) if big.area else 0.0
        f["cl_major_norm"] = float(major / np.sqrt(n_die))
        f["cl_second_area"] = regions[1].area / n_die if len(regions) > 1 else 0.0
        f["cl_other_area"] = sum(p.area for p in regions[1:]) / n_die
    else:
        for k in CLUSTER_KEYS:
            f[k] = 0.0
    return f


CLUSTER_KEYS = [
    "cl_area",
    "cl_radius",
    "cl_eccentricity",
    "cl_solidity",
    "cl_extent",
    "cl_elongation",
    "cl_major_norm",
    "cl_second_area",
    "cl_other_area",
]

FEATURE_NAMES = [
    "fail_ratio",
    "log_dies",
    "cluster_index",
    *[f"radial_{i}" for i in range(len(RADIAL_EDGES) - 1)],
    "edge_density",
    "edge_contrast",
    *[f"outer_sector_{i}" for i in range(N_SECTORS)],
    *[f"inner_sector_{i}" for i in range(N_SECTORS)],
    "outer_cv",
    "inner_cv",
    "n_clusters",
    *CLUSTER_KEYS,
]


def extract(maps: pd.Series, n_jobs: int = -1, batch_size: int = 512) -> pd.DataFrame:
    """Feature table for a Series of wafer maps, index preserved."""
    from joblib import Parallel, delayed

    def _batch(chunk):
        return [wafer_features(m) for m in chunk]

    values = maps.to_list()
    chunks = [values[i : i + batch_size] for i in range(0, len(values), batch_size)]
    results = Parallel(n_jobs=n_jobs)(delayed(_batch)(c) for c in chunks)
    rows = [row for chunk in results for row in chunk]
    return pd.DataFrame(rows, index=maps.index, columns=FEATURE_NAMES)
