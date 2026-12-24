import json

import pandas as pd

from fleetscore.pipeline import run_demo, week_of


def test_week_of_monday():
    ts = pd.Series([pd.Timestamp("2026-11-25T10:00Z").timestamp()]).astype(int)
    assert week_of(ts).iloc[0] == "2026-11-23"


def test_run_demo_small(tmp_path):
    r = run_demo(tmp_path / "o", tmp_path / "d", tmp_path / "docs", n_drivers=6, weeks=2, seed=3,
                 verbose=False)
    assert r["segmentation"]["exact_one_to_one"]
    assert r["coaching_reports"] >= 1
    for f in ("trip_trace.png", "leaderboard.png", "detection_quality.png"):
        assert (tmp_path / "docs" / f).stat().st_size > 10_000
    for f in ("fleet_leaderboard.xlsx", "metrics.json", "trips_scored.csv", "events_detected.csv"):
        assert (tmp_path / "o" / f).exists()
    saved = json.loads((tmp_path / "o" / "metrics.json").read_text())
    assert saved["summary"]["drivers"] == 6
    lb = pd.read_excel(tmp_path / "o" / "fleet_leaderboard.xlsx")
    assert lb.score.is_monotonic_decreasing
    assert len(list((tmp_path / "o" / "coaching").glob("*.html"))) == r["coaching_reports"]
