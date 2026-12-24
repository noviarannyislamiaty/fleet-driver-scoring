import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fleetscore import cli
from fleetscore.api import app
from fleetscore.service import load_model, score_trip_frame


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture
def trip_df(one_trip):
    return one_trip[0]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_score_trip_json(client, trip_df):
    pings = trip_df[["ts", "speed_kmh", "ax", "ay", "speed_limit_kmh", "road_type"]].to_dict("records")
    r = client.post("/score-trip", json={"driver_id": "DRV-T01", "pings": pings})
    assert r.status_code == 200
    body = r.json()
    assert body["driver_id"] == "DRV-T01"
    assert 0 <= body["score"]["trip_score"] <= 100
    assert body["summary"]["distance_km"] > 0
    assert isinstance(body["events"], list)


def test_score_trip_json_too_few_pings(client):
    r = client.post("/score-trip", json={"pings": [{"ts": 1, "speed_kmh": 1, "ax": 0, "ay": 0,
                                                    "speed_limit_kmh": 50}]})
    assert r.status_code == 422


def test_score_trip_json_negative_speed_rejected(client, trip_df):
    pings = trip_df[["ts", "speed_kmh", "ax", "ay", "speed_limit_kmh"]].head(40).to_dict("records")
    pings[3]["speed_kmh"] = -5
    assert client.post("/score-trip", json={"pings": pings}).status_code == 422


def test_score_trip_csv_upload(client, trip_df):
    buf = io.BytesIO(trip_df.to_csv(index=False).encode())
    r = client.post("/score-trip-csv", files={"file": ("trip.csv", buf, "text/csv")})
    assert r.status_code == 200 and r.json()["driver_id"] == "DRV-T01"


def test_score_trip_csv_missing_column(client, trip_df):
    buf = io.BytesIO(trip_df.drop(columns=["ax"]).to_csv(index=False).encode())
    r = client.post("/score-trip-csv", files={"file": ("trip.csv", buf, "text/csv")})
    assert r.status_code == 422 and "missing" in r.json()["detail"]


def test_api_and_service_agree(client, trip_df):
    direct = score_trip_frame(trip_df, load_model())
    buf = io.BytesIO(trip_df.to_csv(index=False).encode())
    via = client.post("/score-trip-csv", files={"file": ("t.csv", buf, "text/csv")}).json()
    assert via["score"]["trip_score"] == direct["score"]["trip_score"]


def test_cli_score_trip(tmp_path, trip_df, capsys):
    p = tmp_path / "t.csv"
    trip_df.to_csv(p, index=False)
    assert cli.main(["score-trip", str(p)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "score" in out and "events" not in out


def test_cli_score_trip_bad_file(tmp_path, capsys):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"ts": [1, 2]}).to_csv(p, index=False)
    assert cli.main(["score-trip", str(p)]) == 2


def test_cli_simulate_and_segment(tmp_path, capsys):
    p = tmp_path / "p.csv"
    assert cli.main(["simulate", "--drivers", "1", "--weeks", "1", "--out", str(p)]) == 0
    df = pd.read_csv(p)
    assert cli.main(["segment", str(p)]) == 0
    out = capsys.readouterr().out
    assert out.count("-S0") == df.trip_id.nunique()


def test_sample_files_present_and_scoreable():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    trip = pd.read_csv(root / "data" / "sample" / "sample_trip.csv")
    assert score_trip_frame(trip, load_model())["summary"]["distance_km"] > 0
