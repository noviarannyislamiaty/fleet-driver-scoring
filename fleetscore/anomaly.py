"""Unsupervised anomalous-trip flagging with an Isolation Forest."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["harsh_per_100km", "speeding_per_100km", "erratic_per_h", "over_limit_share",
            "max_over_limit_ratio", "jerk_std", "ay_std", "mean_moving_speed_kmh"]


def trip_features(trips: pd.DataFrame) -> pd.DataFrame:
    km = trips["distance_km"].clip(lower=0.5)
    h = (trips["moving_s"] / 3600).clip(lower=1 / 60)
    f = pd.DataFrame(index=trips.index)
    f["harsh_per_100km"] = (trips.n_harsh_brake + trips.n_harsh_accel + trips.n_harsh_corner) / km * 100
    f["speeding_per_100km"] = trips.n_speeding / km * 100
    f["erratic_per_h"] = trips.n_erratic / h
    f["over_limit_share"] = trips.over_limit_share
    f["max_over_limit_ratio"] = trips.get("max_over_limit_ratio", pd.Series(1.0, index=trips.index))
    f["jerk_std"] = trips.jerk_std
    f["ay_std"] = trips.ay_std
    f["mean_moving_speed_kmh"] = trips.mean_moving_speed_kmh
    return f[FEATURES].fillna(0.0)


def fit_flag(trips: pd.DataFrame, contamination: float = 0.03, seed: int = 0):
    """Return (scores, flags, fitted (scaler, model)). Higher score = more anomalous."""
    X = trip_features(trips)
    scaler = StandardScaler().fit(X)
    model = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed)
    model.fit(scaler.transform(X))
    scores = -model.score_samples(scaler.transform(X))
    flags = model.predict(scaler.transform(X)) == -1
    return scores, flags, (scaler, model)


def evaluate(scores, labels, flags=None) -> dict:
    labels = np.asarray(labels, dtype=bool)
    k = int(labels.sum())
    order = np.argsort(-np.asarray(scores))
    out = {"n_trips": int(len(labels)), "n_anomalous": k,
           "roc_auc": round(float(roc_auc_score(labels, scores)), 3),
           "avg_precision": round(float(average_precision_score(labels, scores)), 3),
           "precision_at_k": round(float(labels[order[:k]].mean()), 3) if k else 0.0}
    if flags is not None:
        flags = np.asarray(flags, dtype=bool)
        tp = int((flags & labels).sum())
        out.update({"n_flagged": int(flags.sum()),
                    "flag_precision": round(tp / flags.sum(), 3) if flags.sum() else 0.0,
                    "flag_recall": round(tp / k, 3) if k else 0.0})
    return out
