"""Lot-grouped train/val/test splits.

Wafers in the same lot share patterns (93% of adjacent defect pairs match), so a
wafer-level random split leaks near-duplicates into the test set. Every split here
keeps each lot entirely in one partition, while balancing the wafer-level class mix
across partitions as closely as lot boundaries allow.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PARTITIONS = ("train", "val", "test")


def lot_grouped_split(
    labels: pd.Series,
    lots: pd.Series,
    n_folds: int = 7,
    seed: int = 42,
) -> pd.Series:
    """Assign each wafer to train / val / test with no lot crossing partitions.

    Uses StratifiedGroupKFold with ``n_folds`` folds: fold 0 becomes test, fold 1
    becomes val, the rest train (about 72 / 14 / 14 with the default 7 folds).

    Returns a Series of partition names aligned to ``labels.index``.
    """
    if not labels.index.equals(lots.index):
        raise ValueError("labels and lots must share the same index")
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    partition = np.full(len(labels), "train", dtype=object)
    folds = sgkf.split(np.zeros(len(labels)), labels.to_numpy(), groups=lots.to_numpy())
    for fold, (_, idx) in enumerate(folds):
        if fold == 0:
            partition[idx] = "test"
        elif fold == 1:
            partition[idx] = "val"
    return pd.Series(partition, index=labels.index, name="partition")


def check_no_lot_leakage(partition: pd.Series, lots: pd.Series) -> None:
    """Raise if any lot appears in more than one partition."""
    per_lot = partition.groupby(lots).nunique()
    leaked = per_lot[per_lot > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} lots span multiple partitions, e.g. {leaked.index[0]}")


def class_mix(labels: pd.Series, partition: pd.Series) -> pd.DataFrame:
    """Class share per partition (columns) for a quick balance check."""
    return pd.crosstab(labels, partition, normalize="columns").reindex(
        columns=[p for p in PARTITIONS if p in set(partition)]
    )
