import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wafer_triage.viz import plot_examples, plot_wafer  # noqa: E402


def _maps(n):
    rng = np.random.default_rng(0)
    return [rng.integers(0, 3, size=(8, 8)).astype(np.uint8) for _ in range(n)]


def test_plot_wafer_draws_image():
    ax = plot_wafer(_maps(1)[0], title="w1")
    assert len(ax.images) == 1
    assert ax.get_title() == "w1"


def test_plot_examples_grid_shape_and_short_classes():
    df = pd.DataFrame({"wafer_map": _maps(5), "failure_type": ["A", "A", "A", "B", "B"]})
    fig = plot_examples(df, ["A", "B"], n_per_class=3)
    axes = fig.axes
    assert len(axes) == 6
    drawn = sum(1 for ax in axes if ax.images)
    assert drawn == 5  # class B has only 2 examples; the third slot is blank
