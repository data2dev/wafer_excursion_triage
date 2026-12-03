import numpy as np
import pandas as pd

from wafer_triage.data import _unwrap_label, clean


def test_unwrap_label_variants():
    assert _unwrap_label(np.array([["Center"]], dtype=object)) == "Center"
    assert _unwrap_label(np.array([], dtype=object).reshape(0, 0)) is None
    assert _unwrap_label([]) is None
    assert _unwrap_label("Scratch") == "Scratch"
    assert _unwrap_label("") is None
    assert _unwrap_label(None) is None


def _raw_frame():
    good = np.array([[0, 1, 1], [1, 2, 1], [0, 1, 0]], dtype=np.uint8)
    blank = np.zeros((2, 2), dtype=np.uint8)
    return pd.DataFrame(
        {
            "waferMap": [good, blank],
            "dieSize": [6.0, 0.0],
            "lotName": ["lot1", "lot1"],
            "waferIndex": [1.0, 2.0],
            "trianTestLabel": [np.array([["Training"]], dtype=object), np.array([], dtype=object)],
            "failureType": [np.array([["Loc"]], dtype=object), np.array([], dtype=object)],
        }
    )


def test_clean_columns_and_counts():
    df = clean(_raw_frame())
    assert df.loc[0, "failure_type"] == "Loc"
    assert pd.isna(df.loc[1, "failure_type"])
    assert list(df["labeled"]) == [True, False]
    assert df.loc[0, "split"] == "Training"
    assert pd.isna(df.loc[1, "split"])
    assert df.loc[0, "fail_dies"] == 1
    assert df.loc[0, "total_dies"] == 6
    assert abs(df.loc[0, "fail_ratio"] - 1 / 6) < 1e-9
    assert pd.isna(df.loc[1, "fail_ratio"])
    assert (df.loc[0, "map_rows"], df.loc[0, "map_cols"]) == (3, 3)


def test_read_raw_falls_back_to_latin1(tmp_path, monkeypatch):
    """LSWMD.pkl is a Python 2 pickle: pd.read_pickle raises UnicodeDecodeError."""
    import wafer_triage.data as data

    path = tmp_path / "raw.pkl"
    _raw_frame().to_pickle(path)

    def py2_failure(*args, **kwargs):
        raise UnicodeDecodeError("ascii", b"\x9a", 0, 1, "ordinal not in range(128)")

    monkeypatch.setattr(data.pd, "read_pickle", py2_failure)
    raw = data.read_raw(path)
    assert list(raw.columns) == list(_raw_frame().columns)
    assert len(raw) == 2


def test_load_cached_writes_then_reads(tmp_path):
    from wafer_triage.data import load_cached

    raw_path = tmp_path / "LSWMD.pkl"
    cache = tmp_path / "processed" / "clean.pkl"
    _raw_frame().to_pickle(raw_path)

    first = load_cached(raw_path, cache=cache)
    assert cache.exists()
    raw_path.unlink()  # second call must not need the raw file
    second = load_cached(raw_path, cache=cache)
    assert len(first) == len(second) == 2
    assert second.loc[0, "failure_type"] == "Loc"
