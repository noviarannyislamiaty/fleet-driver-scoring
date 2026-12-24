import numpy as np
import pandas as pd

from fleetscore.evaluation import match_events
from fleetscore.segmentation import detect_stops, segment_trips, segmentation_accuracy


def _ev(rows):
    return pd.DataFrame(rows, columns=["trip_id", "type", "start_ts", "end_ts"])


def test_match_perfect():
    g = _ev([("a", "harsh_brake", 10, 13), ("a", "harsh_brake", 50, 52)])
    m = match_events(g, g)["harsh_brake"]
    assert (m["tp"], m["fp"], m["fn"], m["f1"]) == (2, 0, 0, 1.0)


def test_match_fp_fn_and_type_separation():
    g = _ev([("a", "harsh_brake", 10, 13), ("a", "speeding", 100, 160)])
    d = _ev([("a", "harsh_brake", 300, 302), ("a", "speeding", 110, 150)])
    m = match_events(d, g)
    assert m["harsh_brake"]["tp"] == 0 and m["harsh_brake"]["fp"] == 1 and m["harsh_brake"]["fn"] == 1
    assert m["speeding"]["recall"] == 1.0


def test_match_is_one_to_one_and_trip_scoped():
    g = _ev([("a", "harsh_brake", 10, 13)])
    d = _ev([("a", "harsh_brake", 10, 12), ("a", "harsh_brake", 11, 13), ("b", "harsh_brake", 10, 13)])
    m = match_events(d, g)["harsh_brake"]
    assert m["tp"] == 1 and m["fp"] == 2


def test_match_tolerance():
    g = _ev([("a", "harsh_brake", 10, 13)])
    d = _ev([("a", "harsh_brake", 15, 17)])
    assert match_events(d, g, tolerance_s=2)["harsh_brake"]["tp"] == 1
    assert match_events(d, g, tolerance_s=0)["harsh_brake"]["tp"] == 0


def test_match_handles_duplicate_indices():
    g = pd.concat([_ev([("a", "harsh_brake", 10, 13)]), _ev([("b", "harsh_brake", 10, 13)])])
    m = match_events(g, g)["harsh_brake"]
    assert m["tp"] == 2 and m["fp"] == 0


def test_segment_splits_on_gap():
    df = pd.DataFrame({"vehicle_id": "V", "ts": list(range(0, 100)) + list(range(1000, 1100))})
    s = segment_trips(df, gap_s=180)
    assert s.seg_trip_id.nunique() == 2


def test_segment_short_gap_kept_together():
    df = pd.DataFrame({"vehicle_id": "V", "ts": list(range(0, 100)) + list(range(150, 200))})
    assert segment_trips(df, gap_s=180).seg_trip_id.nunique() == 1


def test_segment_separates_vehicles():
    df = pd.DataFrame({"vehicle_id": ["A"] * 5 + ["B"] * 5, "ts": list(range(5)) * 2})
    assert segment_trips(df).seg_trip_id.nunique() == 2


def test_segmentation_recovers_simulated_trips(sim):
    pings, _, truth = sim
    acc = segmentation_accuracy(segment_trips(pings))
    assert acc["n_segmented"] == len(truth)
    assert acc["exact_one_to_one"] and acc["min_purity"] == 1.0


def test_long_engine_on_idle_does_not_split_trip(constant_trip):
    df = constant_trip(600, speed=0)  # 10 min stationary but pinging
    assert segment_trips(df).seg_trip_id.nunique() == 1


def test_detect_stops(constant_trip):
    df = constant_trip(300, speed=30)
    df.loc[100:159, "speed_kmh"] = 0.3
    df.loc[200:209, "speed_kmh"] = 0.3  # too short
    st = detect_stops(df, 2.0, 30)
    assert len(st) == 1 and st.duration_s.iloc[0] == 60
