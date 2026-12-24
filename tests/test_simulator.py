import numpy as np
import pandas as pd

from fleetscore.simulator import (EPOCH, PING_COLUMNS, ROAD_LIMITS_KMH, make_fleet,
                                  simulate_fleet, simulate_trip)


def test_make_fleet_size_and_ids():
    f = make_fleet(40, seed=1)
    assert len(f) == 40
    assert f[0].driver_id == "DRV-001" and f[-1].vehicle_id == "VAN-040"
    assert len({p.driver_id for p in f}) == 40


def test_make_fleet_deterministic():
    assert [p.to_dict() for p in make_fleet(5, 9)] == [p.to_dict() for p in make_fleet(5, 9)]


def test_fleet_has_low_mileage_drivers():
    f = make_fleet(40, seed=7)
    assert any(p.days_per_week <= 2 for p in f)
    assert any(p.days_per_week == 5 for p in f)


def test_epoch_is_monday():
    assert pd.Timestamp(EPOCH, unit="s").weekday() == 0


def test_trip_columns_and_1hz(one_trip):
    df, _ = one_trip
    assert list(df.columns) == PING_COLUMNS
    assert df.ts.is_monotonic_increasing
    assert df.ts.diff().dropna().max() <= 10  # only short dropouts


def test_trip_physical_ranges(one_trip):
    df, _ = one_trip
    assert (df.speed_kmh >= 0).all()
    assert df.speed_kmh.max() < 160
    assert set(df.road_type) <= set(ROAD_LIMITS_KMH)
    assert set(df.speed_limit_kmh) <= set(ROAD_LIMITS_KMH.values())


def test_trip_starts_and_ends_stationary(one_trip):
    df, _ = one_trip
    assert df.speed_kmh.iloc[0] < 3 and df.speed_kmh.iloc[-1] < 3


def test_gt_events_inside_trip(one_trip):
    df, ev = one_trip
    for e in ev:
        assert df.ts.min() <= e["start_ts"] < e["end_ts"] <= df.ts.max() + 10
        assert e["type"] in {"harsh_brake", "harsh_accel", "harsh_corner", "speeding", "erratic", "idling"}


def test_high_risk_driver_gets_more_harsh_events(profile):
    from dataclasses import replace
    rng = np.random.default_rng(0)
    lo = sum(1 for _ in range(15) for e in simulate_trip(rng, replace(profile, risk=0.3), "a", 0, duration_s=1200)[1]
             if e["type"] == "harsh_brake")
    rng = np.random.default_rng(0)
    hi = sum(1 for _ in range(15) for e in simulate_trip(rng, replace(profile, risk=3.0), "a", 0, duration_s=1200)[1]
             if e["type"] == "harsh_brake")
    assert hi > lo * 2


def test_simulate_fleet_outputs(sim, small_fleet):
    pings, gt, truth = sim
    assert truth.trip_id.is_unique
    assert set(pings.driver_id) == {p.driver_id for p in small_fleet}
    assert set(gt.trip_id) <= set(truth.trip_id)
    assert truth.anomalous.dtype == bool


def test_trips_do_not_overlap_per_vehicle(sim):
    _, _, truth = sim
    for _, g in truth.sort_values("start_ts").groupby("driver_id"):
        assert (g.start_ts.values[1:] > g.end_ts.values[:-1]).all()


def test_simulate_fleet_deterministic(small_fleet):
    a = simulate_fleet(small_fleet[:2], weeks=1, seed=1)[0]
    b = simulate_fleet(small_fleet[:2], weeks=1, seed=1)[0]
    pd.testing.assert_frame_equal(a, b)
