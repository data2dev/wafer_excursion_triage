# Edge-Loc excursion: SPC → OCAP → commonality → containment

Reproduce with:

```bash
python scripts/predict_oof.py     # ~6 min: out-of-fold ADC predictions for every labeled wafer
python scripts/run_excursion.py   # ~1 min: line simulation, SPC, commonality, containment
```

Raw numbers are in `summary.json`. Tables: `commonality.csv`, `lots_at_risk.csv`,
`pm_log.csv`, `robustness.csv`.

## What's real and what's simulated

| Part | Real or simulated |
|---|---|
| Wafer maps and pattern labels | **Real** (WM-811K) |
| ADC classification of every wafer | **Real model output**, out-of-fold: each wafer is classified by a model that never saw its lot |
| Production dates, process route, tools, PM log | Simulated (WM-811K has none of these) |
| The excursion | Simulated timing and tool. Real Edge-Loc wafers of the **same product** are swapped into the affected lots |

The normal line uses lots where no defect pattern covers 20% or more of the wafers.
WM-811K over-represents excursion lots, which would make the baseline unrealistically
noisy.

## The scenario

- **Line:** 60 days, 30 lots per day (1,800 lots, 42,649 wafers), route DEP → ETCH → CMP
  with 3 / 4 / 3 tools.
- **Root cause (hidden from the analysis):** a PM on **ETC03** on Oct 15 at 07:00 (chuck /
  clamp ring replaced) leaves it mis-set. Afterwards, 25% of its lots are hit, and in a
  hit lot about 60% of wafers show Edge-Loc.
- Other ETCH tools also had PMs in the same weeks, so the PM log alone doesn't give the
  answer away.

## 1. Detect: SPC

Daily p-chart of the share of wafers that ADC classifies as Edge-Loc. Limits come from
the first 30 days (Phase I). The baseline rate is 2.1% and the UCL is about 3.7%.

![Edge-Loc p-chart](spc_excursion_pattern.png)

**Signal on Oct 16** (1 day after the PM): 5.6%, rule 1 (beyond 3σ).

Chart method by pattern (`spc.py`):
- **Edge-Loc:** plain p-chart with Western Electric rules 1–4. The Laney sigma ratio was
  ≤ 1, so no overdispersion correction was needed.
- **Loc:** Laney p′. Wafers in a lot are correlated, so the binomial sigma is too narrow.
- **Rare patterns** (n·p̄ < 5 per day: Center, Donut, Edge-Ring, Near-full, Random,
  Scratch): exact binomial limits, rule 1 only. One lot with a few Donut wafers would
  otherwise look like a 5σ event.
- Rules apply to increases only. A drop in a defect rate isn't an action item, and
  "8 in a row below the center line" fires constantly on skewed rare-event data.

![All patterns](spc_all_patterns.png)

The only other Phase II signal: **Donut on Oct 17**, one lot (L47-1393, 9 wafers). That is
an isolated single-lot event, handled separately from the Edge-Loc excursion.

## 2. Commonality: which tool?

Edge-Loc rate by step and tool over the signal window (Oct 14–16), each tool compared
with the other tools at its step (one-sided Fisher exact test, Bonferroni-adjusted over
all 10 tools):

| Step / tool | Wafers | Edge-Loc rate (window) | Rate (baseline) | Adjusted p |
|---|---|---|---|---|
| **ETCH / ETC03** | 395 | **8.9%** | 2.4% | **1.6e-7** |
| DEP / DEP03 | 458 | 5.5% | 2.1% | 0.12 |
| all others | | 1.7–4.0% | 1.8–2.3% | 1.0 |

![Commonality](commonality.png)

Every step shows a little excess in the window, because the affected lots pass through
all three steps. Only ETC03 stands out. Its timeline shows the rise starting right after
its Oct 15 PM, and nothing similar after the other ETCH PMs:

![Tool timeline](tool_timeline.png)

**Action:** inhibit ETC03 on Oct 17 at 08:00 and check the chuck / clamp ring set-up.

## 3. Contain: lots at risk

Every lot processed on ETC03 between its PM (Oct 15 07:00) and the inhibit (Oct 17 08:00):
**10 lots, 238 wafers**. Each lot is rolled up and given a triage call:

| Triage | Lots | Rule | Disposition |
|---|---|---|---|
| systematic | 2 | Edge-Loc on ≥ 30% of wafers | HOLD, engineering review of every wafer |
| isolated | 3 | 1–3 Edge-Loc wafers | HOLD flagged wafers, release the rest |
| clean | 5 | no Edge-Loc | release after a sample review |

Both lots that were actually hit are called systematic and held. ADC flagged 24 of the
27 swapped-in Edge-Loc wafers. The 3 it missed were classified as `none` (2) and `Loc` (1),
which is why the systematic call holds the **whole** lot rather than only the flagged
wafers. All 3 misses had ADC confidence below 0.95, so they also went to manual review
(see `reports/review/`). The 3 "isolated" lots carry normal background Edge-Loc wafers (the baseline is
about 2%), so they need a look but aren't part of the excursion. Wafers with ADC
confidence below 0.95 are counted per lot for manual review: 36 of the 238.

## 4. Close out

After the inhibit, the Edge-Loc chart stays in control for the remaining 13 days, at a
mean of 2.1%, the same as baseline.

## Robustness

The demo scenario uses seed 0. Re-running the same scenario with 8 seeds (`robustness.csv`):
ETC03 was identified as the top tool, with no Edge-Loc false alarm before the PM, in
**7 of 8** runs. The median time to detection was 1 day. In the one miss (seed 5), the
chart fired the same day as the PM, and with so few hit lots in the window, DEP01
happened to line up with them by chance. This is why the tool timeline and the PM log
are part of the check, not the p-value alone.

## Limits

- The route, tools and timing are simulated. A real line would add confounders: lots
  sharing tools across steps, queue time, chamber-level (not only tool-level) effects,
  and rework.
- ADC is the feature-based baseline (macro-F1 0.86). Scratch is weak (F1 0.48), which
  is one reason Edge-Loc was chosen for this scenario.
- Lot and slot structure come from WM-811K lots that are partly labeled. Only labeled
  wafers are on the line, so lots hold 5–25 wafers rather than a full 25.
