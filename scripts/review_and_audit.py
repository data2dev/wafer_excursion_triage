"""Manual-review routing and label audit on the out-of-fold ADC predictions.

Inputs:  data/processed/wm811k_clean.pkl, data/processed/oof_predictions.parquet
Outputs: reports/review/ (figures, routing_curve.csv, audit_examples.csv, summary.json)

Usage:
    python scripts/review_and_audit.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from wafer_triage import data, review, viz  # noqa: E402

OOF = Path("data/processed/oof_predictions.parquet")
OUT = Path("reports/review")
CLASSES = data.FAILURE_TYPES
AUDIT_CONFIDENCE = 0.98
AUDIT_PAIRS = [
    ("Scratch", "none"),
    ("Edge-Ring", "Edge-Loc"),
    ("Loc", "Edge-Loc"),
    ("none", "Edge-Loc"),
]


def plot_curve(curve: pd.DataFrame, chosen: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.plot(curve["review_share"], curve["errors_caught"], color=viz.SERIES[0], lw=2)
    pt = curve.loc[np.isclose(curve["threshold"], chosen)].iloc[0]
    ax.plot(
        pt["review_share"],
        pt["errors_caught"],
        "o",
        ms=8,
        color=viz.SERIES[1],
        markeredgecolor="white",
    )
    ax.annotate(
        f"confidence < {chosen:.2f}\n{pt['review_share']:.1%} reviewed, "
        f"{pt['errors_caught']:.0%} of errors caught",
        (pt["review_share"], pt["errors_caught"]),
        xytext=(10, -28),
        textcoords="offset points",
        fontsize=8.5,
        color=viz.INK,
    )
    ax.set_xlabel("share of wafers sent to manual review", color=viz.INK_2)
    ax.set_title("ADC errors caught by review", loc="left", fontweight="bold", fontsize=10)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    viz.style_axes(ax)
    ax.grid(axis="y", color="#eeeeee")

    ax = axes[1]
    ax.plot(
        curve["review_share"],
        curve["effective_macro_f1"],
        color=viz.SERIES[0],
        lw=2,
        label="macro-F1, all classes",
    )
    ax.plot(
        curve["review_share"],
        curve["effective_recall_Scratch"],
        color=viz.SERIES[2],
        lw=2,
        label="Scratch recall",
    )
    ax.axvline(pt["review_share"], color=viz.INK_2, ls="--", lw=1)
    ax.set_xlabel("share of wafers sent to manual review", color=viz.INK_2)
    ax.set_title("Effective quality after review", loc="left", fontweight="bold", fontsize=10)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    viz.style_axes(ax)
    ax.grid(axis="y", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_examples(maps: pd.Series, groups: list[tuple[str, pd.Index]], path: Path, n=8, seed=3):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(
        len(groups), n, figsize=(1.55 * n + 1.2, 1.7 * len(groups)), squeeze=False
    )
    for r, (label, idx) in enumerate(groups):
        pick = rng.choice(idx, size=min(n, len(idx)), replace=False) if len(idx) else []
        for c in range(n):
            ax = axes[r, c]
            if c < len(pick):
                viz.plot_wafer(maps.loc[pick[c]], ax=ax)
            else:
                ax.axis("off")
        axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
        axes[r, 0].yaxis.set_visible(True)
    viz.wafer_legend(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = data.load_cached()
    lab = df[df["labeled"]]
    oof = pd.read_parquet(OOF).loc[lab.index]
    y = lab["failure_type"].astype(str)
    pred, conf = oof["pred"], oof["confidence"]

    # ---- routing ----
    thresholds = np.round(np.arange(0.40, 0.996, 0.01), 2)
    curve = review.routing_curve(y, pred, conf, thresholds, CLASSES)
    curve.to_csv(OUT / "routing_curve.csv", index=False, float_format="%.4f")
    chosen = review.REVIEW_CONFIDENCE
    plot_curve(curve, chosen, OUT / "routing_curve.png")
    pt = curve.loc[np.isclose(curve["threshold"], chosen)].iloc[0]
    routed = review.route(conf, chosen)
    per_class_routed = routed.groupby(y).mean().reindex(CLASSES)

    # ---- audit: duplicates ----
    dup = review.duplicate_groups(lab["wafer_map"])
    dup_summary = review.summarize_duplicates(dup, y, lab["lot"], lab["split"])
    # do duplicates leak across our CV folds? (a wafer's twin trained the model that scored it)
    fold = oof["fold"]
    twin_in_other_fold = pd.Series(False, index=lab.index)
    for _, members in dup.groupby(dup).groups.items():
        f = fold.loc[members]
        if f.nunique() > 1:
            twin_in_other_fold.loc[members] = True
    clean = ~twin_in_other_fold
    leak = {
        "wafers_with_twin_in_other_fold": int(twin_in_other_fold.sum()),
        "macro_f1_all": float(f1_score(y, pred, labels=CLASSES, average="macro")),
        "macro_f1_excluding_twins": float(
            f1_score(y[clean], pred[clean], labels=CLASSES, average="macro")
        ),
    }
    conflicts = dup[dup.map(y.groupby(dup).nunique()) > 1]

    # ---- audit: confident disagreements ----
    cd = review.confident_disagreements(y, pred, conf, AUDIT_CONFIDENCE)
    pair_counts = (
        pd.DataFrame({"label": y[cd], "pred": pred[cd]})
        .value_counts()
        .rename("wafers")
        .reset_index()
    )
    groups = [
        (f"label {t}\nADC {p}", cd.index[cd & (y == t) & (pred == p)]) for t, p in AUDIT_PAIRS
    ]
    plot_examples(lab["wafer_map"], groups, OUT / "audit_confident_disagreements.png")
    if len(conflicts):
        conf_groups = list(conflicts.groupby(conflicts).groups.values())[:8]
        fig, axes = plt.subplots(
            2, len(conf_groups), figsize=(1.6 * len(conf_groups), 3.8), squeeze=False
        )
        for c, members in enumerate(conf_groups):
            for r, wid in enumerate(list(members)[:2]):
                viz.plot_wafer(
                    lab.at[wid, "wafer_map"], ax=axes[r, c], title=f"{lab.at[wid, 'lot']}\n{y[wid]}"
                )
        fig.suptitle("Identical maps, different labels", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        fig.savefig(OUT / "audit_duplicate_conflicts.png", dpi=90)
        plt.close(fig)

    examples = pd.DataFrame(
        {
            "label": y[cd],
            "adc": pred[cd],
            "confidence": conf[cd],
            "lot": lab.loc[cd, "lot"],
            "wafer_index": lab.loc[cd, "wafer_index"],
        }
    )
    examples.sort_values("confidence", ascending=False).to_csv(
        OUT / "audit_examples.csv", float_format="%.4f"
    )
    pair_counts.to_csv(OUT / "audit_pair_counts.csv", index=False)

    summary = {
        "routing": {
            "threshold": chosen,
            "review_share": float(pt["review_share"]),
            "review_wafers": int(pt["review_wafers"]),
            "errors_caught": float(pt["errors_caught"]),
            "auto_accuracy": float(pt["auto_accuracy"]),
            "macro_f1_before_review": leak["macro_f1_all"],
            "effective_macro_f1": float(pt["effective_macro_f1"]),
            "scratch_recall_before": float((pred[y == "Scratch"] == "Scratch").mean()),
            "scratch_recall_effective": float(pt["effective_recall_Scratch"]),
            "routed_share_by_true_class": per_class_routed.round(4).to_dict(),
        },
        "duplicates": {**dup_summary, **leak},
        "confident_disagreements": {
            "min_confidence": AUDIT_CONFIDENCE,
            "wafers": int(cd.sum()),
            "top_pairs": pair_counts.head(8).to_dict(orient="records"),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
