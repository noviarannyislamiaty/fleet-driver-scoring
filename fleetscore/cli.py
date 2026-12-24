"""Command-line interface.

  python -m fleetscore.cli demo                 # full 40-driver x 4-week demo
  python -m fleetscore.cli simulate --drivers 3 --weeks 1 --out pings.csv
  python -m fleetscore.cli score-trip data/sample/sample_trip.csv
  python -m fleetscore.cli segment data/sample/sample_day_stream.csv
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fleetscore", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the end-to-end demo and write outputs")
    d.add_argument("--drivers", type=int, default=40)
    d.add_argument("--weeks", type=int, default=4)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--out", default="outputs")
    d.add_argument("--data", default="data")
    d.add_argument("--docs", default="docs")
    s = sub.add_parser("simulate", help="simulate pings to CSV")
    s.add_argument("--drivers", type=int, default=3)
    s.add_argument("--weeks", type=int, default=1)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", required=True)
    t = sub.add_parser("score-trip", help="score one trip CSV and print JSON")
    t.add_argument("csv")
    t.add_argument("--model", default=None)
    t.add_argument("--events", action="store_true", help="include the event list")
    g = sub.add_parser("segment", help="split a raw ping stream into trips")
    g.add_argument("csv")
    g.add_argument("--gap", type=int, default=180)
    a = ap.parse_args(argv)

    if a.cmd == "demo":
        from .pipeline import run_demo
        r = run_demo(a.out, a.data, a.docs, a.drivers, a.weeks, a.seed)
        print(json.dumps({"summary": r["summary"], "scoring": r["scoring"], "anomaly": r["anomaly"]},
                         indent=2, default=float))
    elif a.cmd == "simulate":
        from .simulator import make_fleet, simulate_fleet
        pings, gt, _ = simulate_fleet(make_fleet(a.drivers, a.seed), a.weeks, a.seed + 4)
        pings.to_csv(a.out, index=False)
        print(f"wrote {len(pings)} pings, {pings.trip_id.nunique()} trips, {len(gt)} ground-truth events")
    elif a.cmd == "score-trip":
        from .service import load_model, score_trip_frame
        try:
            out = score_trip_frame(pd.read_csv(a.csv), load_model(a.model))
        except (ValueError, FileNotFoundError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        if not a.events:
            out.pop("events")
        print(json.dumps(out, indent=2, default=float))
    elif a.cmd == "segment":
        from .segmentation import segment_trips
        df = pd.read_csv(a.csv)
        if "vehicle_id" not in df:
            df["vehicle_id"] = "VAN"
        seg = segment_trips(df, a.gap)
        summ = seg.groupby("seg_trip_id").agg(start_ts=("ts", "min"), end_ts=("ts", "max"),
                                             pings=("ts", "size")).reset_index()
        print(summ.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
