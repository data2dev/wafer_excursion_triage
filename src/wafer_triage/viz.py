"""Plotting helpers for wafer maps."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# 0 = no die, 1 = passing die, 2 = failing die
NO_DIE = "#ffffff"
PASS_DIE = "#d9d9d9"
FAIL_DIE = "#257de0"
WAFER_CMAP = ListedColormap([NO_DIE, PASS_DIE, FAIL_DIE])

INK = "#191919"
INK_2 = "#666666"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def style_axes(ax) -> None:
    """Recessive axes: no top/right spines, light grid, secondary-ink ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_wafer(wafer_map, ax=None, title: str | None = None):
    """Draw one wafer map: white = no die, gray = pass, blue = fail."""
    if ax is None:
        _, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(np.asarray(wafer_map), cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, color=INK)
    return ax


def wafer_legend(fig) -> None:
    handles = [
        Patch(facecolor=PASS_DIE, label="pass die"),
        Patch(facecolor=FAIL_DIE, label="fail die"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)


def plot_examples(
    df: pd.DataFrame,
    classes: list[str],
    n_per_class: int = 5,
    seed: int = 0,
    label_col: str = "failure_type",
):
    """Grid of random example wafer maps: one row per class."""
    fig, axes = plt.subplots(
        len(classes),
        n_per_class,
        figsize=(1.6 * n_per_class, 1.7 * len(classes)),
        squeeze=False,
    )
    rng = np.random.default_rng(seed)
    for r, cls in enumerate(classes):
        pool = df.index[df[label_col] == cls]
        picks = rng.choice(pool, size=min(n_per_class, len(pool)), replace=False)
        for c in range(n_per_class):
            ax = axes[r, c]
            if c < len(picks):
                row = df.loc[picks[c]]
                plot_wafer(row["wafer_map"], ax=ax)
            else:
                ax.axis("off")
        axes[r, 0].set_ylabel(cls, rotation=0, ha="right", va="center", fontsize=10, color=INK)
        axes[r, 0].yaxis.set_visible(True)
    wafer_legend(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig
