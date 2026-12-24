import math

import numpy as np
import pandas as pd
import pytest

from fleetscore.config import FuelConfig, ScoringConfig
from fleetscore.evaluation import match_events
from fleetscore.fuel import idle_costs
from fleetscore.scoring import (FleetModel, fit_fleet_model, score_drivers, score_from_smr,
                                score_trip, shrink)
from fleetscore.trip import process_trip, validate_pings


def test_validate_rejects_missing_columns(constant_trip):
    with pytest.raises(ValueError, match="missing"):
        validate_pings(constant_trip(50).drop(columns=["ax"]))


def test_validate_rejects_short_trip(constant_trip):
    with pytest.raises(ValueError, match="at least 30"):
        validate_pings(constant_trip(10))


def test_validate_rejects_negative_speed(constant_trip):
    df = constant_trip(50)
    df.loc[3, "speed_kmh"] = -1
    with pytest.raises(ValueError):
        validate_pings(df)


def test_distance_of_constant_speed(constant_trip):
    _, _, s = process_trip(constant_trip(360, speed=60))
    assert s["distance_km"] == pytest.approx(6.0, rel=0.01)
    assert s["km_urban"] == pytest.approx(s["distance_km"])


def test_excess_idle(constant_trip):
    df = constant_trip(400, speed=30)
    df.loc[100:299, "speed_kmh"] = 0
    _, _, s = process_trip(df)
    assert s["excess_idle_s"] == pytest.approx(200 - FuelConfig().policy_idle_s, abs=4)


def test_minimal_columns_accepted(constant_trip):
    df = constant_trip(60)[["ts", "speed_kmh", "ax", "ay", "speed_limit_kmh"]]
    _, ev, s = process_trip(df)
    assert s["km_unknown"] > 0


def test_detection_quality_on_simulation(sim, processed):
    _, gt, _ = sim
    _, events = processed
    m = match_events(events, gt)
    for t in ("harsh_brake", "harsh_corner", "speeding", "idling"):
        assert m[t]["precision"] >= 0.85, (t, m[t])
        assert m[t]["recall"] >= 0.85, (t, m[t])


def test_score_from_smr_calibration():
    m = FleetModel({"urban": 1, "arterial": 1, "highway": 1, "unknown": 1}, 5, 1, 75, 25, {})
    assert score_from_smr(1.0, m) == 75
    assert score_from_smr(2.0, m) == 50
    assert score_from_smr(100.0, m) == 0
    assert score_from_smr(0.01, m) == 100


def test_score_monotone_decreasing():
    m = FleetModel({"urban": 1, "arterial": 1, "highway": 1, "unknown": 1}, 5, 1, 75, 25, {})
    vals = [score_from_smr(s, m) for s in np.linspace(0.3, 3, 20)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_shrink_pulls_toward_one_more_for_low_exposure():
    m = FleetModel({}, alpha=5.0, phi=1.0, base_score=75, points_per_doubling=25, weights={})
    low = shrink([4], [1], m)[0]     # raw ratio 4 on tiny exposure
    high = shrink([400], [100], m)[0]  # raw ratio 4 on big exposure
    assert 1 < low < high < 4


def test_shrink_no_events_no_exposure_is_prior():
    m = FleetModel({}, alpha=3.0, phi=1.0, base_score=75, points_per_doubling=25, weights={})
    assert shrink([0], [0], m)[0] == pytest.approx(1.0)


def test_fit_model_road_rates(processed):
    trips, events = processed
    m = fit_fleet_model(trips, events)
    assert m.rate_per_km["urban"] > m.rate_per_km["highway"]  # exposure adjustment matters
    assert m.alpha > 0 and 0 < m.phi <= max(m.weights.values())


def test_fit_model_roundtrip_dict(processed):
    m = fit_fleet_model(*processed)
    assert FleetModel.from_dict(m.to_dict()) == m


def test_score_drivers_shapes(processed):
    trips, events = processed
    m = fit_fleet_model(trips, events)
    s = score_drivers(trips, events, m)
    assert len(s) == trips.driver_id.nunique()
    assert s.score.between(0, 100).all()
    assert (s.expected > 0).all()


def test_weighted_penalty_matches_weights(processed):
    trips, events = processed
    m = fit_fleet_model(trips, events)
    s = score_drivers(trips, events, m)
    w = ScoringConfig().weights
    assert s.observed.sum() == pytest.approx(events.type.map(w).fillna(0).sum())


def test_expected_equals_observed_fleet_wide(processed):
    """Indirect standardisation: fleet-wide expected penalty equals observed."""
    trips, events = processed
    m = fit_fleet_model(trips, events)
    s = score_drivers(trips, events, m)
    assert s.expected.sum() == pytest.approx(s.observed.sum(), rel=1e-6)


def test_weekly_scores(processed):
    trips, events = processed
    m = fit_fleet_model(trips, events)
    w = score_drivers(trips, events, m, keys=("driver_id", "week"))
    assert w.week.nunique() == 2


def test_score_trip_clean_trip_scores_high(processed, constant_trip):
    m = fit_fleet_model(*processed)
    _, ev, s = process_trip(constant_trip(600, speed=40))
    r = score_trip(s, ev, m)
    assert r["penalty_points"] == 0 and r["trip_score"] > 75


def test_score_trip_bad_trip_scores_lower(processed, constant_trip):
    m = fit_fleet_model(*processed)
    df = constant_trip(600, speed=40)
    for k in range(50, 550, 50):
        df.loc[k:k + 3, "ax"] = -4.5
    _, ev, s = process_trip(df)
    _, ev_c, s_c = process_trip(constant_trip(600, speed=40))
    clean = score_trip(s_c, ev_c, m)
    assert score_trip(s, ev, m)["trip_score"] < clean["trip_score"]


def test_idle_costs_math():
    trips = pd.DataFrame({"driver_id": ["a", "a"], "idle_s": [3600, 3600], "excess_idle_s": [1800, 0]})
    c = idle_costs(trips, FuelConfig(idle_l_per_h=1.0, fuel_price_per_l=2.0, co2_kg_per_l=2.5))
    row = c.iloc[0]
    assert row.idle_h == 2 and row.idle_cost == 4.0
    assert row.avoidable_idle_l == 0.5 and row.avoidable_cost == 1.0
    assert math.isclose(row.avoidable_co2_kg, 1.25)
