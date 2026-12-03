"""Bake the demo page: demo/template.html + data -> demo/index.html (one self-contained file).

Inputs: outputs of predict_oof.py, run_excursion.py and review_and_audit.py.
Wafer maps are packed 4 dies per byte (0 = no die, 1 = pass, 2 = fail) and base64
encoded, so about 500 real maps fit in roughly 300 KB and the page works offline.

Usage:
    python scripts/build_demo.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wafer_triage import commonality as cm
from wafer_triage import data, review, spc
from wafer_triage.simulate import LineConfig

LINE = Path("data/processed/line_wafers.parquet")
OOF = Path("data/processed/oof_predictions.parquet")
EXC = Path("reports/excursion")
REV = Path("reports/review")
TEMPLATE = Path("demo/template.html")
OUT = Path("demo/index.html")
GALLERY_DAYS = range(40, 51)
AUDIT_PER_PAIR = 6
AUDIT_PAIRS = [("Scratch", "none"), ("Edge-Ring", "Edge-Loc"), ("Loc", "Edge-Loc")]


def pack(m: np.ndarray) -> str:
    flat = np.asarray(m, dtype=np.uint8).ravel()
    pad = (-len(flat)) % 4
    flat = np.concatenate([flat, np.zeros(pad, np.uint8)]).reshape(-1, 4)
    b = flat[:, 0] | (flat[:, 1] << 2) | (flat[:, 2] << 4) | (flat[:, 3] << 6)
    return base64.b64encode(b.astype(np.uint8).tobytes()).decode()


def r(x, nd=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def main() -> int:
    cfg = LineConfig()
    start = pd.Timestamp(cfg.start)
    w = pd.read_parquet(LINE)
    summ = json.loads((EXC / "summary.json").read_text())
    rsum = json.loads((REV / "summary.json").read_text())
    df = data.load_cached()
    maps_needed: set = set()

    # ---- control charts (recomputed exactly as run_excursion does) ----
    days = pd.RangeIndex(cfg.n_days)
    inspected = w.groupby("day").size().reindex(days, fill_value=0)
    base = pd.Series(days < cfg.baseline_days, index=days)
    charts = {}
    for p in data.FAILURE_TYPES:
        if p == "none":
            continue
        d = (w["pred"] == p).groupby(w["day"]).sum().reindex(days, fill_value=0)
        c = spc.p_chart(d, inspected, base)
        charts[p] = {
            "method": c.attrs["method"],
            "cl": r(c["cl"].iloc[0], 5),
            "p": [r(v, 5) for v in c["p"]],
            "ucl": [r(v, 5) for v in c["ucl"]],
            "n": [int(v) for v in c["inspected"]],
            "k": [int(v) for v in c["defects"]],
            "ooc": [i for i in c.index[c["ooc"] & ~c["baseline"]]],
            "rules": {
                int(i): [spc.RULES[x] for x in c.at[i, "rules"]]
                for i in c.index[c["ooc"] & ~c["baseline"]]
            },
        }

    # ---- Edge-Loc gallery around the signal ----
    gal = w[(w["pred"] == cfg.pattern) & w["day"].isin(GALLERY_DAYS)]
    gallery = {
        int(d): g.sort_values("lot")["wafer_id"].astype(int).tolist() for d, g in gal.groupby("day")
    }
    maps_needed |= set(gal["wafer_id"].astype(int))

    # ---- commonality + timeline ----
    common = pd.read_csv(EXC / "commonality.csv")
    step = summ["commonality_top"]["step"]
    tl = cm.daily_rate_by_tool(w, cfg.pattern, step).rolling(3, min_periods=1).mean()
    pm = pd.read_csv(EXC / "pm_log.csv", parse_dates=["time"])

    # ---- lots at risk ----
    lots = pd.read_csv(EXC / "lots_at_risk.csv")
    lot_rows = []
    for _, row in lots.iterrows():
        lw = w[w["lot"] == row["lot"]].sort_values("wafer_index")
        maps_needed |= set(lw["wafer_id"].astype(int))
        lot_rows.append(
            {
                "lot": row["lot"],
                "wafers": int(row["wafers"]),
                "hits": int(row["pattern_wafers"]),
                "review": int(row["low_confidence_wafers"]),
                "triage": row["triage"],
                "disposition": row["disposition"],
                "etch_time": str(lw["ETCH_time"].iloc[0])[:16],
                "w": [
                    [int(a), int(b), c, r(d, 3)]
                    for a, b, c, d in zip(
                        lw["wafer_id"], lw["wafer_index"], lw["pred"], lw["confidence"], strict=True
                    )
                ],
            }
        )

    # ---- other OOC events ----
    events = []
    for ev in summ["other_ooc_events"]:
        lw = w[w["lot"] == ev["top_lot"]].sort_values("wafer_index")
        maps_needed |= set(lw["wafer_id"].astype(int))
        events.append(
            {
                **ev,
                "w": [
                    [int(a), int(b), c, r(d, 3)]
                    for a, b, c, d in zip(
                        lw["wafer_id"], lw["wafer_index"], lw["pred"], lw["confidence"], strict=True
                    )
                ],
            }
        )

    # ---- review & audit examples ----
    curve = pd.read_csv(REV / "routing_curve.csv")
    lab = df[df["labeled"]]
    oof = pd.read_parquet(OOF).loc[lab.index]
    y = lab["failure_type"].astype(str)
    cd = review.confident_disagreements(y, oof["pred"], oof["confidence"], 0.98)
    rng = np.random.default_rng(3)
    audit = []
    for t, p in AUDIT_PAIRS:
        idx = cd.index[cd & (y == t) & (oof["pred"] == p)]
        pick = rng.choice(idx, size=min(AUDIT_PER_PAIR, len(idx)), replace=False)
        maps_needed |= {int(i) for i in pick}
        audit.append(
            {
                "label": t,
                "adc": p,
                "count": int(len(idx)),
                "w": [[int(i), r(oof.at[i, "confidence"], 3)] for i in pick],
            }
        )
    dup = review.duplicate_groups(lab["wafer_map"])
    conflict = dup[dup.map(y.groupby(dup).nunique()) > 1]
    pairs = []
    for _, members in list(conflict.groupby(conflict).groups.items())[:4]:
        ms = list(members)[:2]
        maps_needed |= {int(i) for i in ms}
        pairs.append(
            [
                [int(i), lab.at[i, "lot"], int(lab.at[i, "wafer_index"]), y[i], lab.at[i, "split"]]
                for i in ms
            ]
        )
    missed = w[w["injected_wafer"] & (w["pred"] != cfg.pattern)]

    payload = {
        "start": cfg.start,
        "dates": [str((start + pd.Timedelta(days=int(d))).date()) for d in days],
        "phase1": cfg.baseline_days,
        "pattern": cfg.pattern,
        "summary": summ,
        "review_summary": rsum,
        "charts": charts,
        "gallery": gallery,
        "commonality": [
            {
                **{k: rec[k] for k in ("step", "tool")},
                "wafers_window": int(rec["wafers_window"]),
                "pattern_wafers_window": int(rec["pattern_wafers_window"]),
                "rate_window": r(rec["rate_window"], 5),
                "rate_reference": r(rec["rate_reference"], 5),
                "p_adjusted": float(f"{rec['p_adjusted']:.3g}"),
            }
            for rec in common.to_dict(orient="records")
        ],
        "route": cfg.route,
        "timeline": {t: [r(v, 4) for v in tl[t]] for t in tl.columns},
        "pm": [
            {"step": a, "tool": b, "time": str(c)[:16], "note": d}
            for a, b, c, d in pm[["step", "tool", "time", "note"]].itertuples(index=False)
        ],
        "lots": lot_rows,
        "events": events,
        "curve": curve[["threshold", "review_share", "errors_caught", "effective_macro_f1"]]
        .round(4)
        .to_dict(orient="records"),
        "audit": audit,
        "dup_pairs": pairs,
        "missed": [
            [int(a), b, int(c), d, r(e, 3)]
            for a, b, c, d, e in missed[
                ["wafer_id", "lot", "wafer_index", "pred", "confidence"]
            ].itertuples(index=False)
        ],
        "maps": {
            str(i): [int(m.shape[0]), int(m.shape[1]), pack(m)]
            for i in sorted(maps_needed)
            for m in [np.asarray(df.at[i, "wafer_map"])]
        },
    }
    blob = json.dumps(payload, separators=(",", ":"), default=str)
    blob = blob.replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", blob)
    OUT.write_text(html)
    print(f"maps: {len(payload['maps'])}  data: {len(blob) / 1024:.0f} KB  page: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
