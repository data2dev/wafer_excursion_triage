import numpy as np
import pandas as pd

from wafer_triage.features import FEATURE_NAMES, extract, wafer_features

N = 41


def _blank():
    yy, xx = np.indices((N, N))
    r = np.hypot(yy - N // 2, xx - N // 2) / (N // 2)
    m = np.where(r <= 1.0, 1, 0).astype(np.uint8)
    return m, r


def _center():
    m, r = _blank()
    m[(r < 0.25) & (m > 0)] = 2
    return m


def _edge_ring():
    m, r = _blank()
    m[(r > 0.88) & (m > 0)] = 2
    return m


def _scratch():
    m, _ = _blank()
    for i in range(8, 33):
        m[i, i] = 2
        m[i, i + 1] = 2
    return m


def test_feature_names_and_order():
    f = wafer_features(_center())
    assert list(f) == FEATURE_NAMES
    assert all(np.isfinite(v) for v in f.values())


def test_center_cluster_is_central():
    f = wafer_features(_center())
    assert f["cl_radius"] < 0.15
    assert f["radial_0"] > 0.9
    assert f["edge_contrast"] < 0


def test_edge_ring_is_edge_and_uniform():
    f = wafer_features(_edge_ring())
    assert f["edge_contrast"] > 0.5
    assert f["outer_cv"] < 0.2
    assert f["radial_0"] == 0


def test_edge_loc_arc_is_not_uniform():
    m = _edge_ring()
    m[:, : N // 2][m[:, : N // 2] == 2] = 1  # keep only the right half of the ring
    assert wafer_features(m)["outer_cv"] > wafer_features(_edge_ring())["outer_cv"] + 0.5


def test_scratch_is_elongated():
    assert wafer_features(_scratch())["cl_elongation"] > wafer_features(_center())["cl_elongation"]


def test_rotation_invariance_of_sorted_sectors():
    m = _edge_ring()
    m[:, : N // 2][m[:, : N // 2] == 2] = 1
    a = wafer_features(m)
    b = wafer_features(np.rot90(m))
    for k in [f"outer_sector_{i}" for i in range(8)] + ["outer_cv", "edge_contrast"]:
        assert abs(a[k] - b[k]) < 0.1, k


def test_empty_and_clean_maps():
    assert all(v == 0 for v in wafer_features(np.zeros((5, 5), np.uint8)).values())
    f = wafer_features(_blank()[0])
    assert f["fail_ratio"] == 0 and f["n_clusters"] == 0 and f["cl_area"] == 0


def test_extract_preserves_index():
    maps = pd.Series([_center(), _edge_ring()], index=[10, 20])
    X = extract(maps, n_jobs=1)
    assert list(X.index) == [10, 20]
    assert list(X.columns) == FEATURE_NAMES
