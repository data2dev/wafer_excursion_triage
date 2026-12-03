"""Out-of-fold ADC predictions for every labeled wafer.

The simulated line needs a model prediction for each wafer, made by a model that
never saw that wafer's lot. We use lot-grouped K-fold: each fold's wafers are
predicted by a model trained on the other folds, with the baseline configuration
from reports/baseline_metrics.json.

Output: data/processed/oof_predictions.parquet with columns
    pred, confidence (max class probability), p_<class> for each class, fold

Usage:
    python scripts/predict_oof.py [--folds 5]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from wafer_triage import data

FEATURE_CACHE = Path("data/processed/features_labeled.parquet")
OUT = Path("data/processed/oof_predictions.parquet")
METRICS = Path("reports/baseline_metrics.json")
SEED = 42


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    cfg = json.loads(METRICS.read_text())
    params = cfg["params"]
    feats = cfg["features_used"]

    meta = data.load_cached().drop(columns="wafer_map")
    labeled = meta[meta["labeled"]]
    X = pd.read_parquet(FEATURE_CACHE).loc[labeled.index, feats]
    y = labeled["failure_type"].astype(str)

    classes = data.FAILURE_TYPES
    proba = np.zeros((len(y), len(classes)))
    fold_id = np.zeros(len(y), dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(sgkf.split(X, y, groups=labeled["lot"])):
        t = time.time()
        model = HistGradientBoostingClassifier(
            learning_rate=params["learning_rate"],
            max_iter=params["max_iter"],
            max_leaf_nodes=params["max_leaf_nodes"],
            class_weight=params["class_weight"],
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED,
        ).fit(X.iloc[tr], y.iloc[tr])
        p = model.predict_proba(X.iloc[te])
        order = [list(model.classes_).index(c) for c in classes]
        proba[te] = p[:, order]
        fold_id[te] = k
        print(f"fold {k}: {len(te):,} wafers in {time.time() - t:.0f}s")

    out = pd.DataFrame(proba, index=y.index, columns=[f"p_{c}" for c in classes])
    out.insert(0, "pred", np.array(classes)[proba.argmax(axis=1)])
    out.insert(1, "confidence", proba.max(axis=1))
    out["fold"] = fold_id
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT)
    acc = (out["pred"] == y).mean()
    print(f"wrote {OUT}  ({len(out):,} wafers, out-of-fold accuracy {acc:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
