import numpy as np
import pandas as pd
import pytest

from wafer_triage.split import check_no_lot_leakage, class_mix, lot_grouped_split


def _toy(n_lots=140, per_lot=10, seed=0):
    rng = np.random.default_rng(seed)
    lots, labels = [], []
    classes = ["none", "Center", "Edge-Ring", "Scratch"]
    for i in range(n_lots):
        cls = classes[i % len(classes)]
        for _ in range(per_lot):
            lots.append(f"lot{i}")
            labels.append(cls if rng.random() < 0.7 else "none")
    return pd.Series(labels, name="y"), pd.Series(lots, name="lot")


def test_no_lot_crosses_partitions():
    y, lots = _toy()
    part = lot_grouped_split(y, lots)
    check_no_lot_leakage(part, lots)
    assert set(part) == {"train", "val", "test"}


def test_partition_sizes_roughly_5_1_1():
    y, lots = _toy()
    share = lot_grouped_split(y, lots).value_counts(normalize=True)
    assert 0.6 < share["train"] < 0.8
    assert 0.08 < share["val"] < 0.2
    assert 0.08 < share["test"] < 0.2


def test_class_mix_is_balanced():
    # many small lots, so the balance does not hinge on one sklearn version's shuffle
    y, lots = _toy(n_lots=700, per_lot=5)
    mix = class_mix(y, lot_grouped_split(y, lots))
    assert (mix.max(axis=1) - mix.min(axis=1)).max() < 0.1


def test_deterministic_for_seed():
    y, lots = _toy()
    pd.testing.assert_series_equal(lot_grouped_split(y, lots), lot_grouped_split(y, lots))


def test_leakage_check_raises():
    lots = pd.Series(["a", "a", "b"])
    part = pd.Series(["train", "test", "val"])
    with pytest.raises(AssertionError):
        check_no_lot_leakage(part, lots)


def test_index_mismatch_raises():
    with pytest.raises(ValueError):
        lot_grouped_split(pd.Series(["x"], index=[0]), pd.Series(["l"], index=[1]))
