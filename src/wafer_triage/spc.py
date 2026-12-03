"""Attribute control charts for defect-pattern rates.

Each point is one day: the fraction of inspected wafers that ADC classified with a
given pattern. That is a p-chart (each wafer either has the pattern or not).

Wafers in a lot are strongly correlated (93% of adjacent defect pairs share a
pattern), so day-to-day variation is larger than the binomial model assumes and a
plain p-chart raises false alarms. ``laney=True`` (the default) applies the Laney
p' correction: the binomial sigma is scaled by the observed between-day variation
of the baseline z-scores (moving range / 1.128).

Rare patterns (expected count per day n*p_bar < 5) break the normal approximation:
one lot with two Donut wafers looks like a 5-sigma event. Those charts use exact
binomial limits (the count whose upper-tail probability is 0.135%, matching a
3-sigma limit) and rule 1 only, since run rules assume roughly symmetric noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binom

RARE_NP = 5.0  # below this expected count per period, normal limits are unreliable
ALPHA_3SIGMA = 0.00135  # one-sided tail of a 3-sigma limit

# For defect rates only increases need action, so by default the rules are applied
# to the upper side only. Rare-pattern rates are also skewed (many zero days), which
# makes "8 in a row below the center line" fire constantly on a healthy chart.
RULES = {
    1: "1 point beyond 3 sigma",
    2: "2 of 3 points beyond 2 sigma, same side",
    3: "4 of 5 points beyond 1 sigma, same side",
    4: "8 points in a row on one side of the center line",
}


def p_chart(
    defects: pd.Series,
    inspected: pd.Series,
    baseline: pd.Series,
    laney: bool = True,
    upper_only: bool = True,
) -> pd.DataFrame:
    """Control-chart table for one pattern.

    defects, inspected: counts per period (same index).
    baseline: boolean mask of periods used to set the limits (Phase I).
    """
    defects = defects.astype(float)
    inspected = inspected.astype(float)
    p = defects / inspected
    pbar = defects[baseline].sum() / inspected[baseline].sum()
    sigma = np.sqrt(pbar * (1 - pbar) / inspected)
    sigma_z = 1.0
    if laney and pbar > 0:
        z_base = ((p - pbar) / sigma)[baseline]
        mr = z_base.diff().abs().dropna()
        if len(mr):
            sigma_z = max(float(mr.mean() / 1.128), 1.0)  # never tighter than binomial
    s = sigma * sigma_z
    z = ((p - pbar) / s).where(s > 0, 0.0)
    out = pd.DataFrame(
        {
            "defects": defects.astype(int),
            "inspected": inspected.astype(int),
            "p": p,
            "cl": pbar,
            "ucl": pbar + 3 * s,
            "lcl": (pbar - 3 * s).clip(lower=0),
            "z": z,
            "baseline": baseline.astype(bool),
        }
    )
    rare = bool((inspected * pbar).median() < RARE_NP)
    if rare and pbar > 0:
        ucl_count = binom.ppf(1 - ALPHA_3SIGMA, inspected.astype(int), pbar)
        out["ucl"] = ucl_count / inspected
        out["lcl"] = 0.0
        beyond = defects > ucl_count
        out["rules"] = [[1] if b else [] for b in beyond]
    else:
        out["rules"] = western_electric(out["z"], upper_only=upper_only)
    out["ooc"] = out["rules"].map(bool)
    out.attrs["sigma_z"] = sigma_z
    out.attrs["method"] = (
        "exact binomial, rule 1"
        if rare
        else ("Laney p'" if sigma_z > 1 else "p-chart") + ", Western Electric rules 1-4"
    )
    return out


def western_electric(z: pd.Series, upper_only: bool = False) -> pd.Series:
    """Western Electric rules 1-4 on standardized values.

    Returns, for each point, the list of rule numbers that the point completes.
    """
    v = z.to_numpy(dtype=float)
    hits: list[list[int]] = [[] for _ in v]
    for i in range(len(v)):
        sides = (1,) if upper_only else (1, -1)
        if any(v[i] * side > 3 for side in sides):
            hits[i].append(1)
        for side in sides:
            w3 = v[max(0, i - 2) : i + 1] * side
            if len(w3) == 3 and v[i] * side > 2 and (w3 > 2).sum() >= 2:
                hits[i].append(2)
            w5 = v[max(0, i - 4) : i + 1] * side
            if len(w5) == 5 and v[i] * side > 1 and (w5 > 1).sum() >= 4:
                hits[i].append(3)
            w8 = v[max(0, i - 7) : i + 1] * side
            if len(w8) == 8 and (w8 > 0).all():
                hits[i].append(4)
        hits[i] = sorted(set(hits[i]))
    return pd.Series(hits, index=z.index, name="rules")


def first_signal(chart: pd.DataFrame, after_baseline: bool = True):
    """Index of the first out-of-control point (optionally only after Phase I)."""
    c = chart[~chart["baseline"]] if after_baseline else chart
    flagged = c.index[c["ooc"]]
    return flagged[0] if len(flagged) else None
