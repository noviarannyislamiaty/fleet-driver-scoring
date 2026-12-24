import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetscore.simulator import DriverProfile, make_fleet, simulate_fleet, simulate_trip  # noqa: E402
from fleetscore.trip import process_fleet  # noqa: E402


@pytest.fixture(scope="session")
def small_fleet():
    return make_fleet(5, seed=3)


@pytest.fixture(scope="session")
def sim(small_fleet):
    return simulate_fleet(small_fleet, weeks=2, seed=5, anomaly_rate=0.1)


@pytest.fixture(scope="session")
def processed(sim):
    pings, gt, truth = sim
    trips, events = process_fleet(pings)
    from fleetscore.pipeline import week_of
    trips["week"] = week_of(trips.start_ts)
    events["week"] = week_of(events.start_ts)
    return trips, events


@pytest.fixture
def profile():
    return DriverProfile("DRV-T01", "VAN-T01", risk=1.0, speed_risk=1.0, phone_risk=1.0,
                         idle_habit=0.3, urban_share=0.5, trips_per_day=3, days_per_week=5,
                         weekly_trend=1.0)


@pytest.fixture
def one_trip(profile):
    rng = np.random.default_rng(123)
    return simulate_trip(rng, profile, "T-1", 1_795_392_000 + 8 * 3600, duration_s=1200)


def make_constant_trip(n=300, speed=40.0, limit=50, ax=0.0, ay=0.0, start=1_000_000):
    return pd.DataFrame({"ts": np.arange(start, start + n), "speed_kmh": np.full(n, float(speed)),
                         "ax": np.full(n, ax, dtype=float), "ay": np.full(n, ay, dtype=float),
                         "speed_limit_kmh": np.full(n, limit), "road_type": "urban",
                         "lat": 0.0, "lon": 0.0, "engine_on": 1, "vehicle_id": "VAN-X",
                         "driver_id": "DRV-X"})


@pytest.fixture
def constant_trip():
    return make_constant_trip
