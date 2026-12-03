"""Manual-review routing for ADC, and a label audit.

Routing
-------
ADC classifies every wafer. Wafers whose top-class probability is below
``REVIEW_CONFIDENCE`` go to a person instead of being auto-dispositioned.
``routing_curve`` shows the trade-off: review load vs. errors caught, and the
effective accuracy if reviewers label the routed wafers correctly.

A defect-aware rule (send a ``none`` call to review when any defect has
probability > a) is the same rule: for a ``none`` call, confidence = p(none).

Audit
-----
* Exact duplicate wafer maps (same grid, same die values) that appear more than
  once, often in different lots, sometimes with different labels.
* Confident disagreements: ADC is very sure and disagrees with the label. These
  are review candidates, not automatic relabels: some are model misses, others
  sit on a fuzzy class boundary (Edge-Ring vs. Edge-Loc, Loc vs. Edge-Loc).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REVIEW_CONFIDENCE = 0.95


def route(confidence: pd.Series, threshold: float = REVIEW_CONFIDENCE) -> pd.Series:
    """True where the wafer goes to manual review."""
    return (confidence < threshold).rename("review")


def routing_curve(
    y: pd.Series,
    pred: pd.Series,
    confidence: pd.Series,
    thresholds,
    classes: list[str],
) -> pd.DataFrame:
    """Review load and quality at each confidence threshold.

    ``effective_*`` assumes reviewers label routed wafers correctly.
    """
    err = pred != y
    rows = []
    for t in thresholds:
        r = route(confidence, t)
        eff = pred.where(~r, y)
        auto = ~r
        rows.append(
            {
                "threshold": float(t),
                "review_share": float(r.mean()),
                "review_wafers": int(r.sum()),
                "errors_caught": float(err[r].sum() / max(err.sum(), 1)),
                "auto_accuracy": float((pred[auto] == y[auto]).mean()) if auto.any() else np.nan,
                "effective_macro_f1": float(f1_score(y, eff, labels=classes, average="macro")),
                **{
                    f"effective_recall_{c}": float((eff[y == c] == c).mean())
                    for c in classes
                    if (y == c).any()
                },
            }
        )
    return pd.DataFrame(rows)


def map_hash(wafer_map) -> str:
    """Content hash of a wafer map, including its grid shape."""
    m = np.ascontiguousarray(np.asarray(wafer_map), dtype=np.uint8)
    return hashlib.sha1(m.tobytes() + str(m.shape).encode()).hexdigest()


def duplicate_groups(maps: pd.Series) -> pd.Series:
    """Group id (hash) for every wafer whose map appears more than once; others dropped."""
    h = maps.map(map_hash)
    counts = h.map(h.value_counts())
    return h[counts > 1].rename("dup_group")


def summarize_duplicates(
    dup: pd.Series, labels: pd.Series, lots: pd.Series, split: pd.Series | None = None
) -> dict:
    d = pd.DataFrame({"g": dup, "label": labels.loc[dup.index], "lot": lots.loc[dup.index]})
    agg = d.groupby("g").agg(
        n=("lot", "size"),
        lots=("lot", "nunique"),
        labels=("label", "nunique"),
        all_none=("label", lambda s: (s == "none").all()),
    )
    out = {
        "groups": int(len(agg)),
        "wafers": int(agg["n"].sum()),
        "groups_spanning_lots": int((agg["lots"] > 1).sum()),
        "groups_conflicting_labels": int((agg["labels"] > 1).sum()),
        "groups_all_none": int(agg["all_none"].sum()),
    }
    if split is not None:
        sp = split.loc[dup.index]
        out["groups_spanning_original_train_test"] = int((sp.groupby(dup).nunique() > 1).sum())
    return out


def confident_disagreements(
    y: pd.Series, pred: pd.Series, confidence: pd.Series, min_confidence: float = 0.98
) -> pd.Series:
    """True where ADC is at least ``min_confidence`` sure and disagrees with the label."""
    return ((confidence >= min_confidence) & (pred != y)).rename("confident_disagreement")
