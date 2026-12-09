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
from wafer_triage import data, features, review, spc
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
# intro section: hand-picked, clear examples (each correctly classified at > 99% confidence)
EXAMPLE = 399380  # Edge-Loc arc at the upper left
TEASER = [
    (394481, "Center"),
    (399380, "Edge-Loc"),
    (385168, "Edge-Ring"),
    (693567, "Scratch"),
    (689410, "none"),
]
NOT_EDGE_LOC = [268721, 385240, 221172, 764302, 320787, 768274]
FEATURE_TEXT = [
    ("fail_ratio", "Share of dies that fail"),
    ("edge_contrast", "Edge failure rate minus interior rate"),
    ("outer_cv", "How uneven failures are around the edge (0 = even ring)"),
    ("cl_area", "Size of the biggest failure cluster (share of dies)"),
    ("cluster_index", "How clumped the failures are (0 = scattered)"),
]


def intro_payload(df, lab, oof, y, X):
    """Data for the 'data', 'model' and 'Edge-Loc' sections."""
    from scipy import ndimage
    from skimage import measure

    m = np.asarray(df.at[EXAMPLE, "wafer_map"])
    die, fail = m > 0, m == 2
    rr, theta = features._polar(die)
    outer = features._sector_densities(fail, die, theta, rr >= features.OUTER_R)
    smooth = ndimage.median_filter(fail.astype(np.uint8), size=3) & die
    labels = measure.label(smooth, connectivity=2)
    regions = sorted(measure.regionprops(labels), key=lambda q: q.area, reverse=True)
    mask = (labels == regions[0].label).astype(np.uint8)
    cy, cx = (int(round(v)) for v in regions[0].centroid)
    h, wd = 10, 14
    r0 = int(np.clip(cy - h // 2, 0, m.shape[0] - h))
    c0 = int(np.clip(cx - wd // 2, 0, m.shape[1] - wd))
    crop = ["".join(str(v) for v in row) for row in m[r0 : r0 + h, c0 : c0 + wd]]
    clean = y[y == "none"].index
    feats = [
        {"name": t, "this": r(X.at[EXAMPLE, k], 3), "clean": r(X.loc[clean, k].median(), 3)}
        for k, t in FEATURE_TEXT
    ]
    probs = oof.loc[EXAMPLE, [f"p_{c}" for c in data.FAILURE_TYPES]]
    top3 = probs.sort_values(ascending=False).head(3)
    # clear examples for a screen-share: correct, confident, a visible clump at the edge
    ok = (
        (oof["pred"] == y)
        & (oof["confidence"] > 0.99)
        & (y == "Edge-Loc")
        & (X["cl_area"] > 0.03)
        & (X["edge_contrast"] > 0.15)
        & (X["fail_ratio"] < 0.3)
        & (lab["map_rows"] / lab["map_cols"]).between(0.8, 1.25)  # near-square grids only
    )
    gallery = lab.index[ok].to_series().sample(10, random_state=5).astype(int).tolist()
    radial = [r(X.at[EXAMPLE, f"radial_{i}"], 3) for i in range(5)]
    radial_clean = [r(X.loc[clean, f"radial_{i}"].median(), 3) for i in range(5)]
    return {
        "teaser": [[i, c] for i, c in TEASER],
        "example": EXAMPLE,
        "example_lot": lab.at[EXAMPLE, "lot"],
        "example_slot": int(lab.at[EXAMPLE, "wafer_index"]),
        "example_dies": int(die.sum()),
        "example_fail": int(fail.sum()),
        "shape": list(m.shape),
        "crop": {"r0": r0, "c0": c0, "rows": crop},
        "radial": radial,
        "radial_clean": radial_clean,
        "outer": [r(v, 3) for v in outer],
        "outer_r": features.OUTER_R,
        "cluster_mask": pack(mask),
        "cluster_dies": int(mask.sum()),
        "cluster_radius": r(X.at[EXAMPLE, "cl_radius"], 2),
        "features": feats,
        "label": y[EXAMPLE],
        "top3": [[k[2:], r(v, 4)] for k, v in top3.items()],
        "edge_gallery": gallery,
        "not_edge_loc": [[i, y[i]] for i in NOT_EDGE_LOC],
    }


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
    X = pd.read_parquet("data/processed/features_labeled.parquet")
    intro = intro_payload(df, lab, oof, y, X)
    maps_needed |= {i for i, _ in intro["teaser"]} | set(intro["edge_gallery"])
    maps_needed |= {i for i, _ in intro["not_edge_loc"]}
    baseline_metrics = json.loads(Path("reports/baseline_metrics.json").read_text())
    intro["workflow"] = {
        "total": int(len(df)),
        "labeled": int(df["labeled"].sum()),
        "partitions": baseline_metrics["partition_sizes"],
        "n_features": len(baseline_metrics["features_used"]),
        "params": baseline_metrics["params"],
        "test": baseline_metrics["test_lot_grouped"],
        "scratch_f1": baseline_metrics["per_class_test"]["Scratch"]["f1-score"],
    }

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
        "intro": intro,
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
