"""Download and load the WM-811K wafer map dataset.

Auth: kagglehub reads the ``KAGGLE_API_TOKEN`` environment variable
(locally, or from the GitHub Actions secret of the same name).

Raw columns in LSWMD.pkl:
    waferMap        2-D uint8 array: 0 = no die, 1 = good die, 2 = failing die
    dieSize         number of dies on the wafer
    lotName         lot identifier, e.g. "lot1"
    waferIndex      wafer slot within the lot (1-25)
    trianTestLabel  [["Training"]], [["Test"]] or empty (sic: "trian")
    failureType     [["Center"]], ..., [["none"]] or empty (unlabeled)
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KAGGLE_DATASET = "qingyi/wm811k-wafer-map"
PICKLE_NAME = "LSWMD.pkl"

FAILURE_TYPES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
    "none",
]


def download(dest: str | Path | None = None) -> Path:
    """Download WM-811K via kagglehub and return the path to LSWMD.pkl."""
    import kagglehub

    root = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    matches = list(root.rglob(PICKLE_NAME))
    if not matches:
        raise FileNotFoundError(f"{PICKLE_NAME} not found under {root}")
    src = matches[0]
    if dest is None:
        return src
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / PICKLE_NAME
    if not target.exists():
        target.symlink_to(src)
    return target


def _install_pickle_shim() -> None:
    """LSWMD.pkl was pickled with an old pandas that had ``pandas.indexes``."""
    import pandas.core.indexes as indexes

    sys.modules.setdefault("pandas.indexes", indexes)
    sys.modules.setdefault("pandas.indexes.base", indexes.base)
    sys.modules.setdefault("pandas.indexes.numeric", indexes.base)
    sys.modules.setdefault("pandas.indexes.range", indexes.range)


def _unwrap_label(value) -> str | None:
    """Turn [["Center"]] / [] / "Center" into "Center" or None."""
    if value is None:
        return None
    if isinstance(value, str):
        return value or None
    arr = np.asarray(value, dtype=object)
    if arr.size == 0:
        return None
    label = str(arr.reshape(-1)[0]).strip()
    return label or None


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize the raw WM-811K frame into tidy columns."""
    df = pd.DataFrame(
        {
            "lot": raw["lotName"].astype(str),
            "wafer_index": pd.to_numeric(raw["waferIndex"]).astype(int),
            "die_size": pd.to_numeric(raw["dieSize"]).astype(int),
            "split": raw["trianTestLabel"].map(_unwrap_label),
            "failure_type": raw["failureType"].map(_unwrap_label),
            "wafer_map": raw["waferMap"],
        }
    )
    df["labeled"] = df["failure_type"].notna()
    shapes = df["wafer_map"].map(np.shape)
    df["map_rows"] = shapes.str[0].astype(int)
    df["map_cols"] = shapes.str[1].astype(int)
    df["fail_dies"] = df["wafer_map"].map(lambda m: int((np.asarray(m) == 2).sum()))
    df["total_dies"] = df["wafer_map"].map(lambda m: int((np.asarray(m) > 0).sum()))
    df["fail_ratio"] = df["fail_dies"] / df["total_dies"].where(df["total_dies"] > 0)
    return df


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read LSWMD.pkl as the raw DataFrame.

    The file was pickled under Python 2 with an old pandas, so it needs the
    module shim above and latin-1 decoding of Python 2 byte strings.
    """
    _install_pickle_shim()
    try:
        return pd.read_pickle(path)
    except UnicodeDecodeError:
        pass
    try:
        from pandas.compat.pickle_compat import Unpickler
    except ImportError:  # private pandas API; fall back to the stdlib
        Unpickler = pickle.Unpickler
    with open(path, "rb") as f:
        return Unpickler(f, encoding="latin1").load()


def load(path: str | Path) -> pd.DataFrame:
    """Load LSWMD.pkl from disk and return the cleaned frame."""
    return clean(read_raw(path))


DEFAULT_CACHE = Path("data/processed/wm811k_clean.pkl")


def load_cached(raw_path: str | Path | None = None, cache: str | Path = DEFAULT_CACHE):
    """Return the cleaned frame, reading a modern-pickle cache when present.

    The first call reads LSWMD.pkl (about 30 s, downloading it if
    ``raw_path`` is None) and writes the cache; later calls take a few seconds.
    """
    cache = Path(cache)
    if cache.exists():
        return pd.read_pickle(cache)
    df = load(raw_path if raw_path is not None else download())
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache, protocol=pickle.HIGHEST_PROTOCOL)
    return df
