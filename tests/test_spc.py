import numpy as np
import pandas as pd

from wafer_triage.spc import first_signal, p_chart, western_electric


def _rules(values, upper_only=False):
    return list(western_electric(pd.Series(values, dtype=float), upper_only=upper_only))


def test_rule1_beyond_three_sigma():
    r = _rules([0, 0.5, 3.2, 0, -3.5])
    assert 1 in r[2]
    assert 1 in r[4]
    assert r[0] == [] and r[1] == []


def test_rule2_two_of_three_beyond_two_sigma():
    r = _rules([0, 2.2, 0.5, 2.4])
    assert 2 in r[3]
    assert 2 not in r[1]  # only one point beyond 2 sigma so far


def test_rule3_four_of_five_beyond_one_sigma():
    r = _rules([1.2, 1.5, 0.2, 1.1, 1.3])
    assert 3 in r[4]


def test_rule4_eight_on_one_side():
    r = _rules([0.1] * 8)
    assert 4 in r[7]
    assert all(4 not in x for x in r[:7])


def test_upper_only_ignores_low_side():
    assert _rules([-3.5], upper_only=True) == [[]]
    assert _rules([-0.1] * 8, upper_only=True)[7] == []
    assert 1 in _rules([3.5], upper_only=True)[0]


def _chart_inputs(p, n=400, days=40, shift_at=None, shift_to=None, seed=0):
    rng = np.random.default_rng(seed)
    rates = np.full(days, p)
    if shift_at is not None:
        rates[shift_at:] = shift_to
    inspected = pd.Series(np.full(days, n))
    defects = pd.Series(rng.binomial(n, rates))
    baseline = pd.Series(np.arange(days) < 20)
    return defects, inspected, baseline


def test_p_chart_limits_and_detection():
    d, n, b = _chart_inputs(0.03, shift_at=30, shift_to=0.09)
    chart = p_chart(d, n, b)
    pbar = d[b].sum() / n[b].sum()
    assert np.isclose(chart["cl"].iloc[0], pbar)
    assert (chart["ucl"] > chart["cl"]).all()
    assert chart.attrs["sigma_z"] >= 1.0
    sig = first_signal(chart)
    assert sig is not None and sig >= 30


def test_p_chart_quiet_when_in_control():
    d, n, b = _chart_inputs(0.03, seed=3)
    chart = p_chart(d, n, b)
    assert chart.loc[~chart["baseline"], "ooc"].sum() <= 1


def test_rare_pattern_uses_exact_limits():
    d, n, b = _chart_inputs(0.002)  # n*p = 0.8 per day
    chart = p_chart(d, n, b)
    assert chart.attrs["method"].startswith("exact binomial")
    # the UCL is a whole number of wafers
    assert np.allclose((chart["ucl"] * n) % 1, 0)
    d2 = d.copy()
    d2.iloc[35] = 12
    assert first_signal(p_chart(d2, n, b)) == 35


def test_laney_widens_limits_for_overdispersed_data():
    rng = np.random.default_rng(1)
    days, n = 40, 400
    rates = np.clip(rng.normal(0.05, 0.02, size=days), 0.001, None)  # extra day-to-day noise
    d = pd.Series(rng.binomial(n, rates))
    inspected = pd.Series(np.full(days, n))
    b = pd.Series(np.arange(days) < 30)
    plain = p_chart(d, inspected, b, laney=False)
    laney = p_chart(d, inspected, b, laney=True)
    assert laney.attrs["sigma_z"] > 1.2
    assert (laney["ucl"] > plain["ucl"]).all()
