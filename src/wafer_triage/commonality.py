"""Tool commonality, containment and lot roll-up for an excursion.

These functions take the wafer table from ``simulate`` (or real line data with the
same columns): lot, date or day, one column per process step holding the tool, a
``<step>_time`` column, and ``pred`` (ADC pattern) per wafer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact


def tool_commonality(
    wafers: pd.DataFrame,
    pattern: str,
    steps: list[str],
    window: pd.Series,
    reference: pd.Series,
) -> pd.DataFrame:
    """Rank step/tool combinations by how much the pattern rate rose.

    window: wafers in the suspect period (e.g. the out-of-control days).
    reference: wafers in a known-good period (e.g. the SPC baseline).

    For each tool: pattern rate in the window, rate in the reference period, lift,
    and a one-sided Fisher exact test of this tool vs. the other tools at the same
    step within the window, with a Bonferroni-adjusted p-value across all tools
    tested. Each step also gets a chi-square test across its tools.
    """
    hit = wafers["pred"] == pattern
    rows = []
    for step in steps:
        win = wafers[window]
        table = pd.crosstab(win[step], hit[window])
        step_p = np.nan
        if table.shape == (table.shape[0], 2) and table.shape[0] > 1:
            step_p = chi2_contingency(table.to_numpy())[1]
        for tool in sorted(wafers[step].unique()):
            on = window & (wafers[step] == tool)
            off = window & (wafers[step] != tool)
            ref = reference & (wafers[step] == tool)
            a, b = int(hit[on].sum()), int((~hit[on]).sum())
            c, d = int(hit[off].sum()), int((~hit[off]).sum())
            p_fisher = fisher_exact([[a, b], [c, d]], alternative="greater")[1]
            rate_win = a / max(a + b, 1)
            rate_other = c / max(c + d, 1)
            rate_ref = hit[ref].mean() if ref.any() else np.nan
            rows.append(
                {
                    "step": step,
                    "tool": tool,
                    "wafers_window": a + b,
                    "pattern_wafers_window": a,
                    "rate_window": rate_win,
                    "rate_other_tools": rate_other,
                    "rate_reference": rate_ref,
                    "lift_vs_other_tools": rate_win / rate_other if rate_other > 0 else np.inf,
                    "p_value": p_fisher,
                    "step_chi2_p": step_p,
                }
            )
    out = pd.DataFrame(rows)
    # Bonferroni: every tool at every step is a separate test
    out["p_adjusted"] = (out["p_value"] * len(out)).clip(upper=1.0)
    return out.sort_values("p_value", ignore_index=True)


def daily_rate_by_tool(wafers: pd.DataFrame, pattern: str, step: str) -> pd.DataFrame:
    """Pattern rate per day for each tool at one step (rows: day, columns: tool)."""
    hit = (wafers["pred"] == pattern).rename("hit")
    g = pd.concat([wafers[["day", step]], hit], axis=1).groupby(["day", step])["hit"]
    return g.mean().unstack(step)


def lot_rollup(
    wafers: pd.DataFrame,
    pattern: str,
    systematic_share: float = 0.3,
    review_confidence: float | None = None,
) -> pd.DataFrame:
    """One row per lot: wafers, pattern wafers, share, and a triage call.

    triage:
      systematic  pattern on >= ``systematic_share`` of the lot's wafers
      isolated    pattern on 1-2 wafers, below the systematic share
      clean       no wafers with the pattern
    """
    hit = wafers["pred"] == pattern
    agg = {
        "wafers": ("pred", "size"),
        "pattern_wafers": ("hit", "sum"),
    }
    tmp = wafers.assign(hit=hit)
    if review_confidence is not None and "confidence" in wafers:
        tmp = tmp.assign(low_conf=wafers["confidence"] < review_confidence)
        agg["low_confidence_wafers"] = ("low_conf", "sum")
    lots = tmp.groupby("lot").agg(**agg)
    lots["share"] = lots["pattern_wafers"] / lots["wafers"]
    lots["triage"] = np.select(
        [lots["share"] >= systematic_share, lots["pattern_wafers"] > 0],
        ["systematic", "isolated"],
        "clean",
    )
    return lots.sort_values(["share", "pattern_wafers"], ascending=False)


def lots_at_risk(
    wafers: pd.DataFrame,
    step: str,
    tool: str,
    since: pd.Timestamp,
    until: pd.Timestamp | None = None,
) -> pd.Index:
    """Lots processed on ``tool`` at ``step`` between ``since`` and ``until``."""
    t = wafers[f"{step}_time"]
    m = (wafers[step] == tool) & (t >= since)
    if until is not None:
        m &= t < until
    return pd.Index(wafers.loc[m, "lot"].unique(), name="lot")


DISPOSITION = {
    "systematic": "HOLD: engineering review of every wafer; scrap or downgrade per review",
    "isolated": "HOLD: review flagged wafers, release the rest",
    "clean": "RELEASE after sample review (processed on suspect tool)",
}


def disposition(rollup: pd.DataFrame) -> pd.Series:
    """Suggested disposition text per lot from its triage call."""
    return rollup["triage"].map(DISPOSITION).rename("disposition")
