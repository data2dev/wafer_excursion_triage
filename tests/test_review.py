import numpy as np
import pandas as pd

from wafer_triage import review

CLASSES = ["A", "B", "none"]


def _preds():
    y = pd.Series(["A", "A", "B", "B", "none", "none", "none", "A"])
    pred = pd.Series(["A", "B", "B", "none", "none", "none", "A", "A"])
    conf = pd.Series([0.99, 0.55, 0.97, 0.70, 0.99, 0.98, 0.90, 0.96])
    return y, pred, conf


def test_route_threshold():
    _, _, conf = _preds()
    r = review.route(conf, 0.95)
    assert list(r) == [False, True, False, True, False, False, True, False]


def test_routing_curve_monotonic_and_effective_quality():
    y, pred, conf = _preds()
    curve = review.routing_curve(y, pred, conf, [0.5, 0.8, 0.95, 1.0], CLASSES)
    assert curve["review_share"].is_monotonic_increasing
    assert curve["errors_caught"].is_monotonic_increasing
    # all 3 errors have confidence < 0.95 -> all caught, effective F1 is perfect
    row = curve.loc[curve["threshold"] == 0.95].iloc[0]
    assert row["errors_caught"] == 1.0
    assert np.isclose(row["effective_macro_f1"], 1.0)
    # nothing routed at 0.5 -> effective equals raw
    assert curve.loc[0, "review_share"] == 0


def test_duplicate_groups_and_summary():
    a = np.array([[0, 1], [1, 2]], dtype=np.uint8)
    b = np.array([[0, 1], [2, 2]], dtype=np.uint8)
    a_reshaped = a.reshape(1, 4)  # same values, different grid -> not a duplicate
    maps = pd.Series([a, a.copy(), b, a_reshaped, b.copy()], index=[10, 11, 12, 13, 14])
    dup = review.duplicate_groups(maps)
    assert set(dup.index) == {10, 11, 12, 14}
    assert dup[10] == dup[11] and dup[12] == dup[14] and dup[10] != dup[12]
    labels = pd.Series(["none", "Loc", "none", "none", "none"], index=maps.index)
    lots = pd.Series(["l1", "l2", "l3", "l4", "l3"], index=maps.index)
    split = pd.Series(["Training", "Test", "Training", "Test", "Training"], index=maps.index)
    s = review.summarize_duplicates(dup, labels, lots, split)
    assert s["groups"] == 2
    assert s["wafers"] == 4
    assert s["groups_spanning_lots"] == 1
    assert s["groups_conflicting_labels"] == 1
    assert s["groups_all_none"] == 1
    assert s["groups_spanning_original_train_test"] == 1


def test_confident_disagreements():
    y, pred, conf = _preds()
    cd = review.confident_disagreements(y, pred, conf, 0.85)
    assert list(cd[cd].index) == [6]  # only the 0.90-confidence wrong call
