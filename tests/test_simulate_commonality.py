import numpy as np
import pandas as pd

from wafer_triage import commonality as cm
from wafer_triage.simulate import LineConfig, apply_excursion, build_schedule, explode_to_wafers


def _wafers(n_normal=150, n_donor_lots=30, per_lot=6, seed=0):
    """Normal lots (two products) plus Edge-Loc-heavy donor lots of the same products."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_normal):
        prod = "P1" if i % 2 else "P2"
        for k in range(per_lot):
            truth = "Edge-Loc" if rng.random() < 0.03 else "none"
            rows.append((f"N{i}", k + 1, truth, prod))
    for i in range(n_donor_lots):
        prod = "P1" if i % 2 else "P2"
        for k in range(per_lot):
            rows.append((f"E{i}", k + 1, "Edge-Loc" if k < 5 else "none", prod))
    w = pd.DataFrame(rows, columns=["lot", "wafer_index", "truth", "product"])
    w["pred"] = w["truth"]
    w["confidence"] = 0.9
    return w


def _cfg(**kw):
    base = dict(
        n_days=10,
        lots_per_day=10,
        baseline_days=5,
        excursion_day=6,
        excursion_rate=0.8,
        excursion_wafer_share=0.7,
        routine_pms=3,
        route={"DEP": ["D1", "D2"], "ETCH": ["E1", "E2", "E3"]},
        excursion_tool="E2",
        seed=1,
    )
    base.update(kw)
    return LineConfig(**base)


def _line(cfg, w, end_time=None):
    sched, pm, donors = build_schedule(w, cfg)
    sched = apply_excursion(sched, cfg, end_time=end_time)
    return explode_to_wafers(sched, w, cfg, donors), sched, pm, donors


def test_schedule_is_deterministic_and_uses_each_lot_once():
    w, cfg = _wafers(), _cfg()
    a, pm_a, donors_a = build_schedule(w, cfg)
    b, pm_b, donors_b = build_schedule(w, cfg)
    pd.testing.assert_frame_equal(a, b)
    assert donors_a.keys() == donors_b.keys()
    assert a["source_lot"].is_unique
    assert len(a) == cfg.n_days * cfg.lots_per_day
    assert (pm_a["tool"] == "E2").sum() == 1
    # donors never come from lots that run on the line
    donor_lots = set(w.loc[[i for v in donors_a.values() for i in v], "lot"])
    assert donor_lots.isdisjoint(set(a["source_lot"]))


def test_excursion_only_on_faulty_tool_after_pm_and_before_end():
    w, cfg = _wafers(), _cfg()
    t0 = pd.Timestamp(cfg.start) + pd.Timedelta(days=cfg.excursion_day, hours=cfg.excursion_hour)
    end = t0 + pd.Timedelta(days=2)
    line, sched, _, _ = _line(cfg, w, end_time=end)
    inj = sched[sched["injected"]]
    assert len(inj) > 0
    assert (inj["ETCH"] == "E2").all()
    assert (inj["ETCH_time"] >= t0).all() and (inj["ETCH_time"] < end).all()
    swapped = line[line["injected_wafer"]]
    assert len(swapped) > 0
    assert swapped["lot"].isin(inj["lot"]).all()
    assert (swapped["truth"] == "Edge-Loc").all()


def test_injection_keeps_lot_size_product_and_unique_wafers():
    w, cfg = _wafers(), _cfg()
    line, sched, _, _ = _line(cfg, w)
    sizes = line.groupby("lot").size()
    expected = sched.set_index("lot")["source_lot"].map(w.groupby("lot").size())
    assert (sizes.sort_index() == expected.sort_index()).all()
    assert line["wafer_id"].is_unique
    prod_of_wafer = w["product"]
    assert (line["wafer_id"].map(prod_of_wafer) == line["product"]).all()


def test_ending_excursion_keeps_history_before_end_identical():
    w, cfg = _wafers(), _cfg()
    end = pd.Timestamp(cfg.start) + pd.Timedelta(days=8)
    open_line, *_ = _line(cfg, w)
    ended_line, *_ = _line(cfg, w, end_time=end)
    before = ended_line["ETCH_time"] < end
    assert (
        open_line.loc[before, "wafer_id"].to_numpy()
        == ended_line.loc[before, "wafer_id"].to_numpy()
    ).all()


def test_commonality_finds_the_faulty_tool():
    w, cfg = _wafers(), _cfg()
    line, *_ = _line(cfg, w)
    window = line["day"] >= cfg.excursion_day
    reference = line["day"] < cfg.baseline_days
    res = cm.tool_commonality(line, "Edge-Loc", list(cfg.route), window, reference)
    assert (res.iloc[0]["step"], res.iloc[0]["tool"]) == ("ETCH", "E2")
    assert res.iloc[0]["p_value"] < 0.001
    assert (res["p_adjusted"] >= res["p_value"]).all()
    assert len(res) == 5  # 2 DEP + 3 ETCH tools


def test_lot_rollup_triage_and_disposition():
    line = pd.DataFrame(
        {
            "lot": ["A"] * 10 + ["B"] * 10 + ["C"] * 10,
            "pred": ["Edge-Loc"] * 5 + ["none"] * 5 + ["Edge-Loc"] + ["none"] * 9 + ["none"] * 10,
            "confidence": [0.9] * 29 + [0.4],
        }
    )
    r = cm.lot_rollup(line, "Edge-Loc", review_confidence=0.6)
    assert r.loc["A", "triage"] == "systematic"
    assert r.loc["B", "triage"] == "isolated"
    assert r.loc["C", "triage"] == "clean"
    assert r.loc["C", "low_confidence_wafers"] == 1
    assert cm.disposition(r).loc["A"].startswith("HOLD")
    assert cm.disposition(r).loc["C"].startswith("RELEASE")


def test_lots_at_risk_window():
    t = pd.Timestamp("2026-10-01")
    line = pd.DataFrame(
        {
            "lot": ["a", "b", "c", "d"],
            "ETCH": ["E2", "E2", "E1", "E2"],
            "ETCH_time": [t - pd.Timedelta(hours=1), t, t, t + pd.Timedelta(days=2)],
        }
    )
    lots = cm.lots_at_risk(line, "ETCH", "E2", since=t, until=t + pd.Timedelta(days=1))
    assert list(lots) == ["b"]
