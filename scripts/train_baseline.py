"""Train and evaluate the feature-based baseline classifier.

Steps: load labeled wafers -> spatial features (cached) -> lot-grouped split ->
small grid on the validation set -> refit on train+val -> evaluate on test ->
also evaluate the same config on the dataset's original Training/Test split.

Outputs (reports/ is committed, models/ and data/ are not):
    reports/baseline_metrics.json
    reports/baseline_confusion_matrix.png
    reports/baseline_feature_importance.png
    models/baseline_hgb.joblib

Usage:
    python scripts/train_baseline.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from wafer_triage import data, features, split, viz  # noqa: E402

FEATURE_CACHE = Path("data/processed/features_labeled.parquet")
REPORTS = Path("reports")
MODELS = Path("models")
CLASSES = data.FAILURE_TYPES
DEFECTS = [c for c in CLASSES if c != "none"]
SEED = 42
# Die count identifies the product more than the pattern: with it, the model partly learns
# "which product has which pattern" (val macro-F1 +0.013, mostly on Random). That does not
# transfer to new products, so the default model reads the map only.
PRODUCT_PROXY_FEATURES = ["log_dies"]

GRID = [
    {"max_leaf_nodes": 31, "class_weight": None},
    {"max_leaf_nodes": 31, "class_weight": "balanced"},
    {"max_leaf_nodes": 63, "class_weight": None},
    {"max_leaf_nodes": 63, "class_weight": "balanced"},
]


def make_model(params: dict, max_iter: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=max_iter,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=SEED,
        **params,
    )


def scores(y_true, y_pred) -> dict:
    is_def_true = y_true != "none"
    is_def_pred = y_pred != "none"
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=CLASSES, average="macro"),
        "macro_f1_defects_only": f1_score(y_true, y_pred, labels=DEFECTS, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
        "defect_detection_recall": recall_score(is_def_true, is_def_pred),
        "defect_detection_precision": precision_score(is_def_true, is_def_pred),
    }


def load_features(labeled: pd.DataFrame) -> pd.DataFrame:
    if FEATURE_CACHE.exists():
        X = pd.read_parquet(FEATURE_CACHE)
        if X.index.equals(labeled.index) and list(X.columns) == features.FEATURE_NAMES:
            return X
    t = time.time()
    X = features.extract(labeled["wafer_map"])
    print(f"features: {X.shape} in {time.time() - t:.0f}s")
    FEATURE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    X.to_parquet(FEATURE_CACHE)
    return X


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]:
                color = "white" if norm[i, j] > 0.55 else viz.INK
                ax.text(
                    j,
                    i,
                    f"{norm[i, j]:.0%}\n{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=color,
                )
    ax.set_xlabel("predicted", color=viz.INK_2)
    ax.set_ylabel("true", color=viz.INK_2)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_importance(imp: pd.Series, path: Path) -> None:
    imp = imp.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, color=viz.SERIES[0], height=0.6)
    ax.set_title(
        "Permutation importance (drop in val macro-F1), top 15",
        loc="left",
        fontweight="bold",
        fontsize=11,
    )
    viz.style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="fewer iterations, one config")
    parser.add_argument(
        "--with-die-count",
        action="store_true",
        help="also use log_dies (a product proxy; see PRODUCT_PROXY_FEATURES)",
    )
    args = parser.parse_args()
    max_iter = 60 if args.quick else 300
    grid = GRID[:1] if args.quick else GRID

    df = data.load_cached()
    labeled = df[df["labeled"]]
    X = load_features(labeled)
    if not args.with_die_count:
        X = X.drop(columns=PRODUCT_PROXY_FEATURES)
    print(f"using {X.shape[1]} features")
    y = labeled["failure_type"].astype(str)

    part = split.lot_grouped_split(y, labeled["lot"], seed=SEED)
    split.check_no_lot_leakage(part, labeled["lot"])
    tr, va, te = (part == "train"), (part == "val"), (part == "test")
    print("partition sizes:", part.value_counts().to_dict())

    # model selection on val
    results = []
    for params in grid:
        t = time.time()
        model = make_model(params, max_iter).fit(X[tr], y[tr])
        s = scores(y[va], model.predict(X[va]))
        results.append({**params, **s, "fit_seconds": round(time.time() - t, 1)})
        print(f"{params} -> val macro-F1 {s['macro_f1']:.3f} ({time.time() - t:.0f}s)")
    best = max(results, key=lambda r: r["macro_f1"])
    best_params = {k: best[k] for k in ("max_leaf_nodes", "class_weight")}
    print("best:", best_params)

    # permutation importance on a val sample (selected model, trained on train only)
    sel = make_model(best_params, max_iter).fit(X[tr], y[tr])
    va_idx = y[va].sample(min(6000, int(va.sum())), random_state=SEED).index
    pi = permutation_importance(
        sel,
        X.loc[va_idx],
        y.loc[va_idx],
        scoring="f1_macro",
        n_repeats=3,
        random_state=SEED,
        n_jobs=-1,
    )
    importance = pd.Series(pi.importances_mean, index=X.columns)

    # final: refit on train+val, evaluate on test
    trva = tr | va
    final = make_model(best_params, max_iter).fit(X[trva], y[trva])
    y_pred = pd.Series(final.predict(X[te]), index=y[te].index)
    test_scores = scores(y[te], y_pred)
    report = classification_report(y[te], y_pred, labels=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y[te], y_pred, labels=CLASSES)

    # same config on the dataset's original Training/Test split
    otr = labeled["split"] == "Training"
    ote = labeled["split"] == "Test"
    orig = make_model(best_params, max_iter).fit(X[otr], y[otr])
    orig_scores = scores(y[ote], orig.predict(X[ote]))

    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    plot_confusion(
        cm,
        REPORTS / "baseline_confusion_matrix.png",
        f"Baseline confusion matrix, lot-grouped test (n={int(te.sum()):,})",
    )
    plot_importance(importance, REPORTS / "baseline_feature_importance.png")
    joblib.dump(
        {"model": final, "features": list(X.columns), "classes": CLASSES},
        MODELS / "baseline_hgb.joblib",
    )

    metrics = {
        "model": "HistGradientBoostingClassifier",
        "params": {**best_params, "max_iter": max_iter, "learning_rate": 0.1},
        "features_used": list(X.columns),
        "uses_die_count": bool(args.with_die_count),
        "partition_sizes": {k: int(v) for k, v in part.value_counts().items()},
        "grid_val_results": results,
        "test_lot_grouped": test_scores,
        "test_original_split": orig_scores,
        "per_class_test": {
            c: {k: round(report[c][k], 4) for k in ("precision", "recall", "f1-score", "support")}
            for c in CLASSES
        },
        "top_features": importance.sort_values(ascending=False).head(15).round(4).to_dict(),
    }
    with open(REPORTS / "baseline_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=float)

    print("\nTEST (lot-grouped):", {k: round(v, 3) for k, v in test_scores.items()})
    print("TEST (original split):", {k: round(v, 3) for k, v in orig_scores.items()})
    print(classification_report(y[te], y_pred, labels=CLASSES, digits=3, zero_division=0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
