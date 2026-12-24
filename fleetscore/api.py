"""FastAPI service: score one uploaded trip.

Run:  uvicorn fleetscore.api:app --reload
"""
from __future__ import annotations

import io

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import __version__
from .service import load_model, score_trip_frame

app = FastAPI(title="Fleet Driver Scoring API (demo, synthetic data)", version=__version__)


class Ping(BaseModel):
    ts: int
    speed_kmh: float = Field(ge=0)
    ax: float
    ay: float
    speed_limit_kmh: float = Field(gt=0)
    road_type: str = "unknown"
    lat: float = 0.0
    lon: float = 0.0
    engine_on: int = 1


class TripIn(BaseModel):
    driver_id: str = "unknown"
    pings: list[Ping] = Field(min_length=30)


def _score(df: pd.DataFrame, driver_id: str) -> dict:
    try:
        out = score_trip_frame(df, load_model())
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    out["driver_id"] = driver_id
    return out


@app.get("/health")
def health():
    m = load_model()
    return {"status": "ok", "version": __version__, "model_alpha": round(m.alpha, 3)}


@app.post("/score-trip")
def score_trip_json(trip: TripIn):
    df = pd.DataFrame([p.model_dump() for p in trip.pings])
    return _score(df, trip.driver_id)


@app.post("/score-trip-csv")
async def score_trip_csv(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > 20_000_000:
        raise HTTPException(status_code=413, detail="file too large (max 20 MB)")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise HTTPException(status_code=400, detail="could not parse CSV")
    driver = str(df["driver_id"].iloc[0]) if "driver_id" in df and len(df) else "unknown"
    return _score(df, driver)
