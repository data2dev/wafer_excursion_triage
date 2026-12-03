"""Run the simulated line, SPC, commonality and containment for the excursion.

Inputs (from earlier steps):
    data/processed/wm811k_clean.pkl       (data.load_cached)
    data/processed/oof_predictions.parquet (scripts/predict_oof.py)

Flow, as an engineer would see it:
    1. Daily p-charts for every pattern, limits from the first 30 days (Phase I).
    2. The first out-of-control signal on any chart after Phase I.
    3. Commonality: which step/tool carries the excess in the signal window.
    4. PM log check for the suspect tool; tool is inhibited the next morning.
    5. Containment: lots run on the suspect tool since that PM, rolled up per lot.
    6. Close-out: the chart after the tool is fixed.

The line is re-simulated with the excursion ending when the tool is inhibited;
all random draws are fixed up front, so everything before that is identical.

Outputs: reports/excursion/ (figures, summary.json, CSVs) and
data/processed/line_wafers.parquet (wafer-level table for the demo page).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wafer_triage import commonality as cm  # noqa: E402
from wafer_triage import data, spc, viz  # noqa: E402
from wafer_triage.review import REVIEW_CONFIDENCE  # noqa: E402
from wafer_triage.simulate import (  # noqa: E402
    LineConfig,
    apply_excursion,
    build_schedule,
    explode_to_wafers,
)

OOF = Path("data/processed/oof_predictions.parquet")
OUT = Path("reports/excursion")
LINE_TABLE = Path("data/processed/line_wafers.parquet")
CRITICAL = "#dc3c3d"


def load_wafers() -> pd.DataFrame:
    meta = data.load_cached().drop(columns="wafer_map")
    labeled = meta[meta["labeled"]]
    oof = pd.read_parquet(OOF)
    w = labeled[["lot", "wafer_index"]].join(oof[["pred", "confidence"]])
    w["truth"] = labeled["failure_type"].astype(str)
    w["product"] = labeled["map_rows"].astype(str) + "x" + labeled["map_cols"].astype(str)
    return w


def daily_charts(wafers: pd.DataFrame, cfg: LineConfig) -> dict[str, pd.DataFrame]:
    days = pd.RangeIndex(cfg.n_days, name="day")
    inspected = wafers.groupby("day").size().reindex(days, fill_value=0)
    baseline = pd.Series(days < cfg.baseline_days, index=days)
    charts = {}
    for pattern in data.FAILURE_TYPES:
        if pattern == "none":
            continue
        defects = (wafers["pred"] == pattern).groupby(wafers["day"]).sum()
        defects = defects.reindex(days, fill_value=0)
        charts[pattern] = spc.p_chart(defects, inspected, baseline)
    return charts


def day_to_date(cfg: LineConfig, day) -> pd.Timestamp:
    return pd.Timestamp(cfg.start) + pd.Timedelta(days=int(day))


def plot_chart(ax, chart: pd.DataFrame, cfg: LineConfig, title: str, events=()):
    x = [day_to_date(cfg, d) for d in chart.index]
    ax.axvspan(
        x[0],
        day_to_date(cfg, cfg.baseline_days) - pd.Timedelta(hours=12),
        color="#f3f3f3",
        zorder=0,
        lw=0,
    )
    ax.step(x, chart["ucl"], where="mid", color=viz.INK_2, lw=1, ls="--")
    ax.axhline(chart["cl"].iloc[0], color=viz.INK_2, lw=1)
    ax.plot(
        x,
        chart["p"],
        color=viz.SERIES[0],
        lw=2,
        marker="o",
        ms=3.5,
        markeredgecolor="white",
        markeredgewidth=0.6,
    )
    ooc = chart[chart["ooc"] & ~chart["baseline"]]
    if len(ooc):
        ax.plot(
            [day_to_date(cfg, d) for d in ooc.index],
            ooc["p"],
            "o",
            ms=7,
            color=CRITICAL,
            markeredgecolor="white",
            markeredgewidth=1,
            zorder=5,
        )
    for when, label in events:
        ax.axvline(when, color=viz.INK, lw=0.8, ls=":")
        ax.annotate(
            label,
            (when, ax.get_ylim()[1]),
            xytext=(3, -10),
            textcoords="offset points",
            fontsize=7.5,
            color=viz.INK,
            va="top",
        )
    ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    viz.style_axes(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)


def _plain(row: pd.Series) -> dict:
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}


def robustness(wafers_src: pd.DataFrame, seeds: int) -> pd.DataFrame:
    """Re-run detection and commonality for several seeds of the same scenario."""
    rows = []
    for seed in range(seeds):
        cfg = replace(LineConfig(), seed=seed)
        sched, pm_log, donors = build_schedule(wafers_src, cfg)
        w = explode_to_wafers(apply_excursion(sched, cfg), wafers_src, cfg, donors)
        charts = daily_charts(w, cfg)
        ch = charts[cfg.pattern]
        d = spc.first_signal(ch)
        pre = int((ch["ooc"] & ~ch["baseline"] & (ch.index < cfg.excursion_day)).sum())
        row = {"seed": seed, "signal_day": d, "pre_excursion_false_alarms": pre}
        if d is not None and d >= cfg.excursion_day:
            win = w["day"].isin(range(max(cfg.baseline_days, d - 2), d + 1))
            c = cm.tool_commonality(
                w, cfg.pattern, list(cfg.route), win, w["day"] < cfg.baseline_days
            )
            row.update(
                {
                    "detection_lag_days": d - cfg.excursion_day,
                    "top_tool": c["tool"][0],
                    "top_p_adjusted": c["p_adjusted"][0],
                    "runner_up_p_adjusted": c["p_adjusted"][1],
                }
            )
        row["correct"] = row.get("top_tool") == cfg.excursion_tool and pre == 0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robustness",
        type=int,
        default=8,
        help="number of seeds for the robustness check (0 to skip)",
    )
    args = parser.parse_args()
    cfg = LineConfig()
    OUT.mkdir(parents=True, exist_ok=True)
    wafers_src = load_wafers()
    sched, pm_log, donors = build_schedule(wafers_src, cfg)

    # pass 1: excursion runs open-ended -> when would SPC catch it?
    w1 = explode_to_wafers(apply_excursion(sched, cfg), wafers_src, cfg, donors)
    charts1 = daily_charts(w1, cfg)
    signal_day = spc.first_signal(charts1[cfg.pattern])
    if signal_day is None:
        raise RuntimeError(f"no {cfg.pattern} signal; strengthen the excursion")

    # response: commonality on the signal window, tool inhibited next morning 08:00
    window_days = range(max(cfg.baseline_days, signal_day - 2), signal_day + 1)
    window = w1["day"].isin(window_days)
    reference = w1["day"] < cfg.baseline_days
    steps = list(cfg.route)
    common = cm.tool_commonality(w1, cfg.pattern, steps, window, reference)
    top = common.iloc[0]
    inhibit = day_to_date(cfg, signal_day + 1) + pd.Timedelta(hours=8)

    # pass 2: same draws, excursion ends at the inhibit
    sched2 = apply_excursion(sched, cfg, end_time=inhibit)
    w = explode_to_wafers(sched2, wafers_src, cfg, donors)
    charts = daily_charts(w, cfg)
    assert spc.first_signal(charts[cfg.pattern]) == signal_day

    # containment: since the suspect tool's last PM before the signal
    tool_pms = pm_log[
        (pm_log["tool"] == top["tool"]) & (pm_log["time"] <= day_to_date(cfg, signal_day + 1))
    ]
    since = tool_pms["time"].max() if len(tool_pms) else day_to_date(cfg, window_days[0])
    at_risk = cm.lots_at_risk(w, top["step"], top["tool"], since, inhibit)
    rollup = cm.lot_rollup(
        w[w["lot"].isin(at_risk)], cfg.pattern, review_confidence=REVIEW_CONFIDENCE
    )
    rollup["disposition"] = cm.disposition(rollup)
    injected = set(sched2.loc[sched2["injected"], "lot"])
    rollup["injected_excursion_lot"] = rollup.index.isin(injected)
    inj_wafers = w.groupby("lot")["injected_wafer"].sum()
    rollup["injected_wafers"] = inj_wafers.reindex(rollup.index).fillna(0).astype(int)

    # close-out: after the fix
    post = charts[cfg.pattern].loc[signal_day + 2 :]
    # every other out-of-control point in Phase II, with a lot roll-up for that day
    other_events = []
    for p, c in charts.items():
        if p == cfg.pattern:
            continue
        for d in c.index[(~c["baseline"]) & c["ooc"]]:
            day_lots = cm.lot_rollup(w[w["day"] == d], p)
            flagged = day_lots[day_lots["pattern_wafers"] > 0]
            other_events.append(
                {
                    "pattern": p,
                    "day": int(d),
                    "date": str(day_to_date(cfg, d).date()),
                    "rate": float(c.loc[d, "p"]),
                    "ucl": float(c.loc[d, "ucl"]),
                    "lots_with_pattern": int(len(flagged)),
                    "top_lot": str(flagged.index[0]) if len(flagged) else None,
                    "top_lot_pattern_wafers": int(flagged["pattern_wafers"].iloc[0])
                    if len(flagged)
                    else 0,
                    "call": "isolated (single lot)" if len(flagged) <= 1 else "multiple lots",
                }
            )

    # ---------- figures ----------
    faulty_pm = pm_log.loc[pm_log["tool"] == cfg.excursion_tool, "time"].iloc[0]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    plot_chart(
        ax,
        charts[cfg.pattern],
        cfg,
        f"{cfg.pattern} wafers per day, ADC ({charts[cfg.pattern].attrs['method']})",
        events=[(inhibit, f"{top['tool']} inhibited")],
    )
    ax.text(0.01, 0.92, "Phase I baseline", transform=ax.transAxes, fontsize=8, color=viz.INK_2)
    fig.tight_layout()
    fig.savefig(OUT / "spc_excursion_pattern.png", dpi=110)
    plt.close(fig)

    patterns = list(charts)
    fig, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True)
    for ax, p in zip(axes.flat, patterns, strict=True):
        plot_chart(ax, charts[p], cfg, p)
    fig.suptitle(
        "Daily defect-pattern p-charts (ADC classification), all patterns",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT / "spc_all_patterns.png", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    step_order = {s: i for i, s in enumerate(cfg.route)}
    c = common.assign(_o=common["step"].map(step_order)).sort_values(["_o", "tool"])
    labels = [f"{s} / {t}" for s, t in zip(c["step"], c["tool"], strict=True)]
    colors = [
        CRITICAL if (s == top["step"] and t == top["tool"]) else viz.SERIES[0]
        for s, t in zip(c["step"], c["tool"], strict=True)
    ]
    bars = ax.barh(labels, c["rate_window"], color=colors, height=0.6)
    ax.bar_label(
        bars,
        labels=[
            f"{r:.1%}  (n={n:,})" for r, n in zip(c["rate_window"], c["wafers_window"], strict=True)
        ],
        padding=4,
        fontsize=8,
        color=viz.INK_2,
    )
    ax.axvline(common["rate_reference"].mean(), color=viz.INK_2, ls="--", lw=1)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(0, c["rate_window"].max() * 1.35)
    ax.set_title(
        f"{cfg.pattern} rate by tool, signal window (dashed: baseline)",
        loc="left",
        fontweight="bold",
        fontsize=10,
    )
    viz.style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "commonality.png", dpi=110)
    plt.close(fig)

    timeline = cm.daily_rate_by_tool(w, cfg.pattern, top["step"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = [day_to_date(cfg, d) for d in timeline.index]
    for i, tool in enumerate(timeline.columns):
        is_top = tool == top["tool"]
        ax.plot(
            x,
            timeline[tool].rolling(3, min_periods=1).mean(),
            color=CRITICAL if is_top else viz.SERIES[i % len(viz.SERIES)],
            lw=2.2 if is_top else 1.2,
            alpha=1 if is_top else 0.7,
            label=tool,
        )
    step_pms = pm_log[pm_log["step"] == top["step"]].reset_index(drop=True)
    for i, pm in step_pms.iterrows():
        ax.axvline(pm["time"], color=viz.INK, lw=0.8, ls=":")
        ax.annotate(
            f"PM {pm['tool']}",
            (pm["time"], 1 - 0.08 * (i % 2)),
            xycoords=("data", "axes fraction"),
            xytext=(3, -4),
            textcoords="offset points",
            fontsize=7.5,
            va="top",
        )
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_title(
        f"{cfg.pattern} rate by {top['step']} tool (3-day rolling) with PM log",
        loc="left",
        fontweight="bold",
        fontsize=10,
    )
    ax.legend(
        frameon=False,
        ncol=len(timeline.columns),
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(0, -0.12),
    )
    viz.style_axes(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(OUT / "tool_timeline.png", dpi=110)
    plt.close(fig)

    # ---------- tables ----------
    common.to_csv(OUT / "commonality.csv", index=False, float_format="%.5g")
    pm_log.to_csv(OUT / "pm_log.csv", index=False)
    rollup.to_csv(OUT / "lots_at_risk.csv", float_format="%.3f")
    w.to_parquet(LINE_TABLE)

    held = rollup["triage"] != "clean"
    detected_inj = rollup.loc[rollup["injected_excursion_lot"], "triage"] != "clean"
    chart = charts[cfg.pattern]
    summary = {
        "pattern": cfg.pattern,
        "line": {
            "days": cfg.n_days,
            "lots": int(w["lot"].nunique()),
            "wafers": len(w),
            "route": cfg.route,
            "phase1_days": cfg.baseline_days,
        },
        "baseline_rate": float(chart["cl"].iloc[0]),
        "laney_sigma_z": float(chart.attrs.get("sigma_z", 1.0)),
        "faulty_pm": str(faulty_pm),
        "first_signal": {
            "day": int(signal_day),
            "date": str(day_to_date(cfg, signal_day).date()),
            "rate": float(chart.loc[signal_day, "p"]),
            "ucl": float(chart.loc[signal_day, "ucl"]),
            "rules": [spc.RULES[r] for r in chart.loc[signal_day, "rules"]],
            "days_after_pm": int(signal_day - cfg.excursion_day),
        },
        "commonality_top": _plain(top),
        "next_best": _plain(common.iloc[1]),
        "tool_inhibited": str(inhibit),
        "containment": {
            "since": str(since),
            "until": str(inhibit),
            "lots_at_risk": int(len(rollup)),
            "wafers_at_risk": int(rollup["wafers"].sum()),
            "triage_counts": rollup["triage"].value_counts().to_dict(),
            "lots_held": int(held.sum()),
            "injected_lots_in_window": int(rollup["injected_excursion_lot"].sum()),
            "injected_lots_held": int(detected_inj.sum()),
            "injected_wafers_in_window": int(rollup["injected_wafers"].sum()),
            "low_confidence_wafers": int(rollup.get("low_confidence_wafers", pd.Series(0)).sum()),
        },
        "close_out": {
            "days_after_fix": int(len(post)),
            "ooc_points_after_fix": int(post["ooc"].sum()),
            "mean_rate_after_fix": float(post["p"].mean()),
        },
        "chart_methods": {p: c.attrs["method"] for p, c in charts.items()},
        "other_ooc_events": other_events,
    }
    if args.robustness:
        rob = robustness(wafers_src, args.robustness)
        rob.to_csv(OUT / "robustness.csv", index=False, float_format="%.3g")
        summary["robustness"] = {
            "seeds": int(len(rob)),
            "correct_tool_no_prior_false_alarm": int(rob["correct"].sum()),
            "median_detection_lag_days": float(rob["detection_lag_days"].median()),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
