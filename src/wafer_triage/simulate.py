"""Simulated production line around real WM-811K lots.

WM-811K has wafer maps and pattern labels but no dates, tools or process steps.
This module builds a plausible line history so the SPC -> OCAP -> commonality
workflow can be exercised on an excursion whose root cause is known:

* Real lots are assigned to production days in random order. The normal line uses
  lots where no single defect pattern covers ``normal_max_share`` or more of the
  wafers: WM-811K over-represents excursion lots (39% of labeled lots are mostly
  defective), which would make the baseline far sicker than a real line.
* Each lot runs through a fixed route of process steps; at each step it is
  processed on one of that step's tools, chosen at random.
* A maintenance (PM) log lists routine PMs on several tools.
* One PM leaves a tool mis-set. From that moment until the tool is taken down,
  each lot it processes is hit with probability ``excursion_rate``. In a hit lot,
  each wafer is, with probability ``excursion_wafer_share``, swapped for a real
  wafer with the excursion pattern **of the same product** (same die grid), so
  lots keep their real size and every map in a lot matches.

Every wafer map stays real; only timing, tool assignment and which wafers sit in
the affected lots are simulated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFAULT_ROUTE = {
    "DEP": ["DEP01", "DEP02", "DEP03"],
    "ETCH": ["ETC01", "ETC02", "ETC03", "ETC04"],
    "CMP": ["CMP01", "CMP02", "CMP03"],
}


@dataclass
class LineConfig:
    start: str = "2026-09-01"
    n_days: int = 60
    lots_per_day: int = 30
    min_wafers: int = 5
    route: dict[str, list[str]] = field(default_factory=lambda: dict(DEFAULT_ROUTE))
    pattern: str = "Edge-Loc"
    excursion_tool: str = "ETC03"
    excursion_day: int = 44  # 0-based day of the faulty PM
    excursion_hour: float = 7.0
    excursion_rate: float = 0.25  # share of the tool's lots that are hit
    excursion_wafer_share: float = 0.6  # share of wafers in a hit lot that show the pattern
    normal_max_share: float = 0.2  # normal lots: every defect pattern below this share
    baseline_days: int = 30
    routine_pms: int = 6
    seed: int = 0


def excursion_step(cfg: LineConfig) -> str:
    return next(s for s, ts in cfg.route.items() if cfg.excursion_tool in ts)


def excursion_start(cfg: LineConfig) -> pd.Timestamp:
    return pd.Timestamp(cfg.start) + pd.Timedelta(days=cfg.excursion_day, hours=cfg.excursion_hour)


def _normal_lots(wafers: pd.DataFrame, cfg: LineConfig) -> list[str]:
    def max_defect_share(s: pd.Series) -> float:
        d = s[s != "none"]
        return d.value_counts().iloc[0] / len(s) if len(d) else 0.0

    per_lot = wafers.groupby("lot").agg(
        n=("truth", "size"),
        products=("product", "nunique"),
        max_share=("truth", max_defect_share),
    )
    ok = (
        (per_lot["n"] >= cfg.min_wafers)
        & (per_lot["products"] == 1)
        & (per_lot["max_share"] < cfg.normal_max_share)
    )
    return sorted(per_lot.index[ok])


def build_schedule(wafers: pd.DataFrame, cfg: LineConfig):
    """Lot schedule, PM log and donor wafers; all random draws fixed by ``cfg.seed``.

    ``wafers`` needs columns: lot, truth (true pattern), product (die-grid key).
    Returns (schedule, pm_log, donors) where donors maps product -> shuffled list of
    wafer ids with the excursion pattern that are not part of any scheduled lot.
    """
    rng = np.random.default_rng(cfg.seed)
    normal = _normal_lots(wafers, cfg)
    n_lots = cfg.n_days * cfg.lots_per_day
    if len(normal) < n_lots:
        raise ValueError(f"need {n_lots} normal lots, have {len(normal)}")

    start = pd.Timestamp(cfg.start)
    days = np.repeat(np.arange(cfg.n_days), cfg.lots_per_day)
    hours = rng.uniform(0, 24, size=n_lots)
    sched = pd.DataFrame(
        {
            "slot": np.arange(n_lots),
            "day": days,
            "start_time": (start + pd.to_timedelta(days, "D") + pd.to_timedelta(hours, "h")).floor(
                "min"
            ),
            "source_lot": rng.choice(normal, size=n_lots, replace=False),
            "u_excursion": rng.uniform(size=n_lots),
        }
    ).sort_values("start_time", ignore_index=True)
    for i, (step, tools) in enumerate(cfg.route.items()):
        sched[step] = rng.choice(tools, size=n_lots)
        sched[f"{step}_time"] = sched["start_time"] + pd.Timedelta(hours=2 + 3 * i)
    sched["inspect_time"] = sched["start_time"] + pd.Timedelta(hours=2 + 3 * len(cfg.route))
    sched["lot"] = [f"L{d + 1:02d}-{i:04d}" for i, d in enumerate(sched["day"])]
    first_product = wafers.groupby("lot")["product"].first()
    sched["product"] = sched["source_lot"].map(first_product)

    # donor wafers: the pattern, same product, from lots that are not on the line
    used = set(sched["source_lot"])
    cand = wafers[(wafers["truth"] == cfg.pattern) & ~wafers["lot"].isin(used)]
    donors = {
        prod: list(rng.permutation(idx.to_numpy()))
        for prod, idx in cand.groupby("product").groups.items()
    }

    # PM log: routine PMs on random tools, plus the faulty one
    all_tools = [(s, t) for s, ts in cfg.route.items() for t in ts]
    picks = rng.choice(len(all_tools), size=cfg.routine_pms, replace=False)
    pm_rows = []
    for k in picks:
        step, tool = all_tools[k]
        if tool == cfg.excursion_tool:
            continue
        day = int(rng.integers(cfg.baseline_days // 2, cfg.n_days - 3))
        when = start + pd.Timedelta(days=day, minutes=int(rng.integers(5 * 60, 9 * 60)))
        pm_rows.append({"step": step, "tool": tool, "time": when, "note": "routine PM"})
    step = excursion_step(cfg)
    # a routine PM on another tool at the same step, so the PM log alone is not the answer
    others = [t for t in cfg.route[step] if t != cfg.excursion_tool]
    pm_rows.append(
        {
            "step": step,
            "tool": str(rng.choice(others)),
            "time": start + pd.Timedelta(days=cfg.excursion_day - 6, hours=6.5),
            "note": "routine PM",
        }
    )
    pm_rows.append(
        {
            "step": step,
            "tool": cfg.excursion_tool,
            "time": excursion_start(cfg),
            "note": "routine PM (chuck / clamp ring replaced)",
        }
    )
    pm_log = pd.DataFrame(pm_rows).sort_values("time", ignore_index=True)
    return sched, pm_log, donors


def apply_excursion(
    sched: pd.DataFrame, cfg: LineConfig, end_time: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Mark lots hit by the faulty tool between its PM and ``end_time``."""
    s = sched.copy()
    step = excursion_step(cfg)
    t_step = s[f"{step}_time"]
    hit = (
        (s[step] == cfg.excursion_tool)
        & (t_step >= excursion_start(cfg))
        & (s["u_excursion"] < cfg.excursion_rate)
    )
    if end_time is not None:
        hit &= t_step < end_time
    s["injected"] = hit
    return s


def explode_to_wafers(
    sched: pd.DataFrame,
    wafers: pd.DataFrame,
    cfg: LineConfig,
    donors: dict[str, list] | None = None,
) -> pd.DataFrame:
    """One row per wafer: schedule columns + the real wafer's truth and ADC prediction.

    In injected lots, a share of wafers is swapped for donor wafers of the same
    product. Donors are used in schedule order, so ending the excursion earlier
    leaves every earlier lot unchanged.
    """
    w = wafers.reset_index().rename(columns={"index": "wafer_id", "lot": "source_lot"})
    w = w.drop(columns=["product"], errors="ignore")
    out = sched.merge(w, on="source_lot", how="left", validate="one_to_many")
    out["injected_wafer"] = False
    if donors is not None and "injected" in out:
        cols = [c for c in w.columns if c not in ("wafer_id", "source_lot", "wafer_index")]
        donor_rows = wafers
        next_free = dict.fromkeys(donors, 0)
        for slot in sched.loc[sched["injected"], "slot"]:
            rows = out.index[out["slot"] == slot]
            prod = out.at[rows[0], "product"]
            pool = donors.get(prod, [])
            u = np.random.default_rng([cfg.seed, int(slot)]).uniform(size=len(rows))
            for r, ui in zip(rows, u, strict=True):
                if ui >= cfg.excursion_wafer_share or next_free.get(prod, 0) >= len(pool):
                    continue
                wid = pool[next_free[prod]]
                next_free[prod] += 1
                out.at[r, "wafer_id"] = wid
                for c in cols:
                    out.at[r, c] = donor_rows.at[wid, c]
                out.at[r, "injected_wafer"] = True
    out["date"] = (pd.Timestamp(cfg.start) + pd.to_timedelta(out["day"], "D")).dt.date
    return out


def simulate(wafers: pd.DataFrame, cfg: LineConfig | None = None, end_time=None):
    """Convenience wrapper: schedule -> excursion -> wafer table, plus the PM log."""
    cfg = cfg or LineConfig()
    sched, pm_log, donors = build_schedule(wafers, cfg)
    sched = apply_excursion(sched, cfg, end_time=end_time)
    return explode_to_wafers(sched, wafers, cfg, donors), pm_log
