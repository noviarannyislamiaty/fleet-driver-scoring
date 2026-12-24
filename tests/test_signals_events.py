import numpy as np
import pandas as pd
import pytest

from fleetscore.config import DetectionConfig
from fleetscore.events import debounce, detect_events, runs
from fleetscore.signals import add_derived, jerk, resample_1hz, rolling_median


def test_runs_basic():
    assert runs(np.array([0, 1, 1, 0, 1])) == [(1, 3), (4, 5)]
    assert runs(np.zeros(4)) == []


def test_debounce_merges_and_drops():
    assert debounce([(0, 2), (3, 5), (20, 21)], min_len=2, merge_gap=3) == [(0, 5)]


def test_debounce_keeps_separate_far_events():
    assert debounce([(0, 3), (10, 13)], 2, 3) == [(0, 3), (10, 13)]


def test_rolling_median_removes_single_spike():
    x = np.zeros(11)
    x[5] = -6
    assert np.abs(rolling_median(x, 3)).max() == 0


def test_rolling_median_window_one_identity():
    x = np.array([1.0, 5.0, 2.0])
    assert np.allclose(rolling_median(x, 1), x)


def test_jerk_of_linear_ramp_is_constant():
    j = jerk(np.arange(10, dtype=float) * 0.5)
    assert np.allclose(j[1:], 0.5) and j[0] == 0


def test_jerk_short_input():
    assert jerk(np.array([1.0])).tolist() == [0.0]


def test_resample_fills_short_gap(constant_trip):
    df = constant_trip(100).drop(index=[40, 41, 42]).reset_index(drop=True)
    r = resample_1hz(df)
    assert len(r) == 100
    assert r.interpolated.sum() == 3


def test_resample_does_not_bridge_long_gap(constant_trip):
    df = constant_trip(100).drop(index=range(30, 60)).reset_index(drop=True)
    r = resample_1hz(df, max_fill_s=5)
    assert len(r) < 100


def test_no_events_on_smooth_cruise(constant_trip):
    ev = detect_events(add_derived(resample_1hz(constant_trip(300, 40, 50))))
    assert ev[ev.type != "idling"].empty


def test_harsh_brake_detected(constant_trip):
    df = constant_trip(200)
    df.loc[100:103, "ax"] = -4.5
    ev = detect_events(add_derived(df))
    assert (ev.type == "harsh_brake").sum() == 1
    assert ev[ev.type == "harsh_brake"].peak.iloc[0] <= -4.0


def test_harsh_accel_and_corner_detected(constant_trip):
    df = constant_trip(200)
    df.loc[50:52, "ax"] = 3.5
    df.loc[120:123, "ay"] = -4.8
    ev = detect_events(add_derived(df))
    assert set(ev.type) >= {"harsh_accel", "harsh_corner"}


def test_single_sample_pothole_is_rejected(constant_trip):
    df = constant_trip(200)
    df.loc[100, "ax"] = -7.0
    assert detect_events(add_derived(df)).empty
    raw = detect_events(add_derived(df), use_debounce=False)
    assert (raw.type == "harsh_brake").sum() == 1  # the ablation baseline does fire


def test_speeding_needs_sustained_excess(constant_trip):
    cfg = DetectionConfig()
    short = constant_trip(200, speed=70, limit=50)
    short.loc[:189, "speed_kmh"] = 45  # only 10 s fast
    assert (detect_events(add_derived(short), cfg).type == "speeding").sum() == 0
    long = constant_trip(200, speed=70, limit=50)
    assert (detect_events(add_derived(long), cfg).type == "speeding").sum() == 1


def test_idle_threshold(constant_trip):
    assert (detect_events(add_derived(constant_trip(100, speed=0))).type == "idling").sum() == 0
    assert (detect_events(add_derived(constant_trip(200, speed=0))).type == "idling").sum() == 1


def test_engine_off_is_not_idle(constant_trip):
    df = constant_trip(300, speed=0)
    df["engine_on"] = 0
    assert detect_events(add_derived(df)).empty


def test_weaving_detected_as_erratic(constant_trip):
    df = constant_trip(200, speed=60, limit=70)
    t = np.arange(60)
    df.loc[60:119, "ay"] = 1.3 * np.sin(2 * np.pi * t / 7)
    ev = detect_events(add_derived(df))
    assert (ev.type == "erratic").sum() == 1


def test_single_turn_is_not_erratic(constant_trip):
    df = constant_trip(200, speed=40)
    df.loc[60:65, "ay"] = 2.0
    assert (detect_events(add_derived(df)).type == "erratic").sum() == 0


def test_event_columns(constant_trip):
    ev = detect_events(add_derived(constant_trip(50)))
    assert list(ev.columns) == ["type", "start_ts", "end_ts", "duration_s", "peak", "speed_kmh", "road_type"]


@pytest.mark.parametrize("val,expected", [(-2.5, 0), (-3.2, 1)])
def test_brake_threshold_boundary(constant_trip, val, expected):
    df = constant_trip(100)
    df.loc[40:44, "ax"] = val
    assert (detect_events(add_derived(df)).type == "harsh_brake").sum() == expected
