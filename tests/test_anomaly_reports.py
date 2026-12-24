import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from fleetscore import anomaly, reports
from fleetscore.fuel import idle_costs
from fleetscore.scoring import fit_fleet_model, score_drivers


def test_trip_features_finite(processed):
    trips, _ = processed
    X = anomaly.trip_features(trips)
    assert list(X.columns) == anomaly.FEATURES
    assert np.isfinite(X.to_numpy()).all()


def test_isolation_forest_ranks_anomalies(sim, processed):
    _, _, truth = sim
    trips, _ = processed
    lab = trips.trip_id.map(truth.set_index("trip_id").anomalous)
    scores, flags, _ = anomaly.fit_flag(trips, contamination=0.1)
    ev = anomaly.evaluate(scores, lab, flags)
    assert ev["roc_auc"] > 0.7
    assert ev["n_flagged"] > 0


def test_evaluate_perfect_ranking():
    r = anomaly.evaluate([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1])
    assert r["roc_auc"] == 1.0 and r["precision_at_k"] == 1.0


def test_fit_flag_deterministic(processed):
    trips, _ = processed
    a, _, _ = anomaly.fit_flag(trips, seed=1)
    b, _, _ = anomaly.fit_flag(trips, seed=1)
    assert np.allclose(a, b)


@pytest.fixture
def coaching_inputs(processed):
    trips, events = processed
    m = fit_fleet_model(trips, events)
    weekly = score_drivers(trips, events, m, keys=("driver_id", "week"))
    weekly["trips"] = 1
    weekly["rank"] = weekly.groupby("week").score.rank(ascending=False, method="min").astype(int)
    for t in reports.RISK_TYPES:
        c = events[events.type == t].groupby(["driver_id", "week"]).size()
        weekly[f"{t}_per_100km"] = (weekly.set_index(["driver_id", "week"]).index.map(c).fillna(0).values
                                    / weekly.km * 100)
    wk = sorted(weekly.week.unique())[-1]
    costs = idle_costs(trips, keys=("driver_id", "week"))
    fw = weekly[weekly.week == wk]
    return weekly, events, costs, fw, wk


def test_build_coaching_content(coaching_inputs):
    weekly, events, costs, fw, wk = coaching_inputs
    drv = fw.driver_id.iloc[0]
    r = reports.build_coaching(drv, weekly, events, costs, fw, wk)
    assert r["driver_id"] == drv and 0 <= r["score"] <= 100
    assert len(r["top_events"]) <= 3
    assert r["focus"] in reports.RISK_TYPES
    assert len(r["trend"]) >= 1 and r["trend"][-1][0] == wk


def test_build_coaching_unknown_week_raises(coaching_inputs):
    weekly, events, costs, fw, wk = coaching_inputs
    with pytest.raises(ValueError):
        reports.build_coaching(fw.driver_id.iloc[0], weekly, events, costs, fw, "1999-01-04")


def test_markdown_and_html_render(coaching_inputs):
    weekly, events, costs, fw, wk = coaching_inputs
    r = reports.build_coaching(fw.driver_id.iloc[0], weekly, events, costs, fw, wk)
    md = reports.render_markdown(r)
    assert md.startswith("# Weekly coaching report") and "fictional" in md
    h = reports.render_html(r)
    assert h.startswith("<!DOCTYPE html>") and "<table>" in h and "**" not in h


def test_top_events_sorted_by_severity():
    ev = pd.DataFrame({"type": ["harsh_brake", "harsh_brake", "harsh_corner"],
                       "peak": [-3.1, -5.5, 3.6], "duration_s": [2, 2, 2]})
    s = reports.severity(ev)
    assert s.iloc[1] > s.iloc[0]


def test_leaderboard_xlsx(tmp_path):
    lb = pd.DataFrame({"rank": [1, 2, 3], "driver_id": ["a", "b", "c"], "score": [90.0, 70.0, 40.0]})
    det = pd.DataFrame({"event_type": ["harsh_brake"], "precision": [0.9]})
    p = tmp_path / "lb.xlsx"
    reports.write_leaderboard_xlsx(p, lb, det, {"drivers": 3})
    wb = load_workbook(p)
    assert wb.sheetnames == ["Leaderboard", "Event detection QA", "Fleet summary"]
    ws = wb["Leaderboard"]
    assert ws["C2"].fill.fgColor.rgb.endswith("C6EFCE") and ws["C4"].fill.fgColor.rgb.endswith("FFC7CE")
    assert ws.freeze_panes == "B2"
