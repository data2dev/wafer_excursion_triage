# Keeping ADC honest: manual-review routing and a label audit

Reproduce with `python scripts/review_and_audit.py` (about 1 minute, after
`scripts/predict_oof.py`). Numbers are in `summary.json`.

Everything here uses **out-of-fold** ADC predictions: each of the 172,950 labeled
wafers is classified by a model that never saw its lot (5-fold, lot-grouped). On these
predictions, accuracy is 0.971 and macro-F1 is 0.846.

## 1. Review routing

ADC auto-classifies a wafer when its top-class probability is at least **0.95**. Any
wafer below that goes to manual review.

| | Value |
|---|---|
| Wafers sent to review | **5.4%** (9,285 of 172,950; about 38 a day on the simulated line) |
| ADC errors that land in review | **66%** |
| Accuracy on auto-classified wafers | 0.990 |
| Macro-F1, ADC alone → after review* | 0.846 → **0.942** |
| Scratch recall, ADC alone → after review* | 0.38 → **0.65** |

\* Assuming reviewers label the routed wafers correctly.

![routing curve](routing_curve.png)

How often wafers get routed depends on the class. 41% of true Scratch wafers, 30% of
Loc and 24% of Edge-Loc go to review, compared with 4% of `none`. Review time goes to
the classes ADC finds hard.

**In the excursion scenario:** ADC missed 3 of the 27 Edge-Loc wafers in the affected
lots (called `Loc` once, `none` twice). All 3 had confidence below 0.95, so **all 3 went
to manual review**. Across the 10 lots at risk, 36 of 238 wafers go to review.

The model is overconfident: a third of its errors come with confidence ≥ 0.95, so they
pass through automatically. Calibration (isotonic or temperature scaling) or a stronger
model would let the same review budget catch more. A defect-aware rule ("send a `none`
call to review if any defect has probability > a") adds nothing: for a `none` call,
the confidence *is* p(none), so it's the same threshold.

## 2. Audit: duplicate wafer maps

**3,250 groups of byte-identical wafer maps** (6,502 wafers). Almost every group spans
two different lots.

- **3,158 of them link the original Training and Test sets.** In each, a Training wafer
  from lots 1–999 reappears in the Test set under a lot number above 40,000, with a
  different slot number. So the dataset's original split leaks about 3,200 wafers from
  Training into Test, most of them labeled `none`.
- **14 groups carry conflicting labels for the same map** (for example `none` in one
  copy and `Loc` or `Edge-Loc` in the other).

![conflicting duplicates](audit_duplicate_conflicts.png)

**Effect on our results is negligible.** 5,192 wafers have a twin in a different CV
fold. Excluding them changes out-of-fold macro-F1 from 0.846 to 0.844, so the
lot-grouped evaluation holds up.

## 3. Audit: confident disagreements

**1,163 wafers** where ADC is at least 98% sure and disagrees with the label. These are
**review candidates, not automatic relabels**. Looking at the maps, they fall into two
kinds:

| Label → ADC | Wafers | What the maps show |
|---|---|---|
| Scratch → none | 282 | Mostly real, thin or broken scratch lines: **the model is wrong**. Its known blind spot, missed with high confidence |
| Edge-Loc → none | 107 | Mix of faint edge clusters and noisy maps |
| none → Edge-Loc | 91 | Several show a dense edge cluster: plausible **label misses** |
| Loc → Edge-Loc | 61 | Clusters touching the edge: a **fuzzy class boundary** |
| Edge-Ring → Edge-Loc | 47 | Partial edge arcs rather than full rings: **boundary**, and ADC's call is arguably right |

![confident disagreements](audit_confident_disagreements.png)

**What to do about it:** the boundary cases call for a shared reference catalog of
example maps for each class, especially to separate Edge-Ring from Edge-Loc and Loc
from Edge-Loc. Labels and ADC then judge against the same definitions. The Scratch
misses call for better line features or a CNN. `audit_examples.csv` lists every
candidate with its lot and slot for review.
