# Baseline: spatial features + gradient boosting

Reproduce with `python scripts/train_baseline.py` (about 7 minutes on 2 CPUs; feature
extraction is cached after the first run). Raw numbers are in `baseline_metrics.json`.

## Setup

- **Data:** the 172,950 labeled WM-811K wafers, 9 classes (8 defect patterns + `none`).
- **Split:** lot-grouped, class-stratified train / val / test = 123,525 / 24,722 / 24,703
  wafers. No lot appears in more than one partition, and the class shares match across
  partitions to within 0.05 percentage points.
- **Features:** 37 size- and rotation-invariant spatial features (`src/wafer_triage/features.py`):
  radial band densities, sorted sector densities (outer band and inner disk), edge
  contrast, a clustering index, and the shape of the largest failing cluster.
- **Model:** `HistGradientBoostingClassifier`. We chose `max_leaf_nodes=63` and
  `class_weight="balanced"` out of 4 configurations by validation macro-F1, then refit
  on train + val.

## Results

| Test set | Macro-F1 | Macro-F1 (8 defect classes) | Accuracy | Defect detection recall / precision |
|---|---|---|---|---|
| **Lot-grouped (ours)** | **0.860** | 0.844 | 0.972 | 0.930 / 0.930 |
| Original Training/Test split | 0.685 | 0.647 | 0.958 | 0.762 / 0.739 |

"Defect detection" collapses the task to pattern vs. `none`, which is the first question
in triage.

Per class on the lot-grouped test set (F1): Edge-Ring 0.97, `none` 0.99, Near-full 0.95,
Random 0.94, Center 0.94, Donut 0.88, Edge-Loc 0.84, Loc 0.76, **Scratch 0.48**.

![confusion matrix](baseline_confusion_matrix.png)

## Observations

1. **Scratch is the weak class.** 40% of Scratch wafers are predicted as `none` and 11%
   as Loc. Scratches are thin and often broken lines, and the 3×3 median filter used for
   cluster features erases a good share of them. Line-specific features (Radon or Hough
   transform, or a skeleton length computed without the median filter) or a CNN are the
   obvious next step.
2. **Loc and Edge-Loc lose most of their errors to `none`** (13% and 9%). Small local
   clusters are close to normal yield loss. These classes are also the ones whose labels
   look least consistent when inspecting the maps.
3. **The original split is much harder (0.685).** Its Training defects are 49% Edge-Ring,
   while its Test defects are mostly Edge-Loc, Loc and Scratch, which are exactly our
   weakest classes. The same model and features score 0.17 lower purely from that shift.
   Published WM-811K numbers often use random wafer-level splits, which leak lots, so
   they are not comparable to either number here.
4. **Die count is a product shortcut and is excluded.** Adding `log_dies` raises val
   macro-F1 by about 0.013 (0.852 vs. 0.865 for the same configuration, mostly on
   Random), because the model learns which product tends to show which pattern. That
   doesn't carry over to new products, so the default model reads the map only. To
   include it, pass `--with-die-count`.
5. **The most important features** (permutation importance, drop in val macro-F1) are
   the largest cluster's area (0.24) and radius (0.13), the clustering index (0.11),
   center density (0.08) and edge contrast (0.06).

![feature importance](baseline_feature_importance.png)

## Next

- Lot-level triage: roll wafer predictions up to the lot and flag systematic vs. isolated
  excursions.
- A CNN on resized maps, compared against this baseline on the same lot-grouped split.
- Better Scratch detection with line features.
