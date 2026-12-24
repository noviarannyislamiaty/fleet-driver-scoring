"""Weekly coaching reports (Markdown + HTML) and the Excel fleet leaderboard."""
from __future__ import annotations

import html
from datetime import datetime, timezone

import numpy as np
import pandas as pd

TIPS = {
    "harsh_brake": "Increase following distance to 3+ seconds and scan further ahead so stops are gradual.",
    "harsh_accel": "Pull away smoothly from stops: aim for ~5 seconds to reach 30 km/h with a loaded van.",
    "harsh_corner": "Brake before the turn, not in it; take corners at walking pace in tight urban streets.",
    "speeding": "Use cruise control / speed limiter on arterials and highways; plan routes with buffer time.",
    "erratic": "Weaving pattern detected - phone must be in the cradle and on Do-Not-Disturb while moving.",
    "idling": "Switch the engine off at deliveries longer than 2 minutes.",
}
LABELS = {"harsh_brake": "Harsh braking", "harsh_accel": "Harsh acceleration",
          "harsh_corner": "Harsh cornering", "speeding": "Speeding", "erratic": "Erratic / phone-like",
          "idling": "Excessive idling"}
RISK_TYPES = ["harsh_brake", "harsh_accel", "harsh_corner", "speeding", "erratic"]


def _fmt_ts(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%a %d %b %H:%M UTC")


def severity(ev: pd.DataFrame) -> pd.Series:
    """Rank events within a report: how far past the threshold, scaled per type."""
    t = ev["type"].to_numpy()
    peak = ev["peak"].to_numpy(dtype=float)
    dur = ev["duration_s"].to_numpy(dtype=float)
    out = np.select(
        [t == "harsh_brake", t == "harsh_accel", t == "harsh_corner", t == "speeding", t == "erratic"],
        [-peak / 3.0, peak / 2.7, peak / 3.5, 1 + peak / 20 + dur / 300, 1.5 + dur / 120], 0.0)
    return pd.Series(out, index=ev.index)


def build_coaching(driver_id: str, weekly: pd.DataFrame, events: pd.DataFrame,
                   costs: pd.DataFrame, fleet_week: pd.DataFrame, week: str) -> dict:
    """Assemble the data of one driver's coaching report for `week`."""
    hist = weekly[weekly.driver_id == driver_id].sort_values("week")
    cur = hist[hist.week == week]
    if cur.empty:
        raise ValueError(f"{driver_id} has no trips in week {week}")
    cur = cur.iloc[0]
    ev = events[(events.driver_id == driver_id) & (events.week == week)].copy()
    risk = ev[ev.type.isin(RISK_TYPES)].copy()
    risk["severity"] = severity(risk)
    top = risk.sort_values("severity", ascending=False).head(3)
    counts = {t: int((ev.type == t).sum()) for t in LABELS}
    km = float(cur.km)
    per100 = {t: (counts[t] / km * 100 if km else 0.0) for t in RISK_TYPES}
    fleet_med = {t: float(fleet_week[f"{t}_per_100km"].median()) for t in RISK_TYPES}
    focus = max(RISK_TYPES, key=lambda t: per100[t] - fleet_med[t])
    c = costs[(costs.driver_id == driver_id) & (costs.week == week)]
    prev = hist[hist.week < week]
    delta = float(cur.score - prev.score.iloc[-1]) if len(prev) else None
    return {
        "driver_id": driver_id, "week": week, "score": float(cur.score), "delta": delta,
        "trend": [(w, round(float(s), 1)) for w, s in zip(hist.week, hist.score)],
        "km": km, "trips": int(cur.trips), "counts": counts, "per100": per100,
        "fleet_median_per100": fleet_med, "focus": focus,
        "top_events": top.to_dict("records"),
        "avoidable_idle_h": float(c.avoidable_idle_h.sum()), "avoidable_cost": float(c.avoidable_cost.sum()),
        "rank": int(cur["rank"]), "n_drivers": int(fleet_week.driver_id.nunique()),
    }


def render_markdown(r: dict) -> str:
    trend = " -> ".join(f"{s:.0f}" for _, s in r["trend"])
    delta = "first week on record" if r["delta"] is None else f"{r['delta']:+.1f} vs last week"
    lines = [
        f"# Weekly coaching report - {r['driver_id']}",
        f"*Week starting {r['week']} - Lintas Kilat Logistics (fictional fleet), synthetic data*", "",
        f"**Safety score: {r['score']:.0f}/100** ({delta}) - rank {r['rank']} of {r['n_drivers']}",
        f"Distance {r['km']:.0f} km over {r['trips']} trips. Score trend (oldest -> newest): {trend}", "",
        "## Events this week", "", "| Event | Count | Per 100 km | Fleet median per 100 km |",
        "|---|---:|---:|---:|",
    ]
    for t in RISK_TYPES:
        lines.append(f"| {LABELS[t]} | {r['counts'][t]} | {r['per100'][t]:.2f} | "
                     f"{r['fleet_median_per100'][t]:.2f} |")
    lines.append(f"| {LABELS['idling']} | {r['counts']['idling']} | - | - |")
    lines += ["", "## Top events to review", ""]
    if r["top_events"]:
        for i, e in enumerate(r["top_events"], 1):
            lines.append(f"{i}. {LABELS[e['type']]} - {_fmt_ts(e['start_ts'])}, {e.get('road_type') or 'road'} "
                         f"road, {e['speed_kmh']:.0f} km/h, {e['duration_s']} s (peak {e['peak']:.1f})")
    else:
        lines.append("No risk events this week - great driving.")
    lines += ["", "## Coaching focus", "", f"- **{LABELS[r['focus']]}**: {TIPS[r['focus']]}"]
    if r["avoidable_idle_h"] > 0:
        lines.append(f"- **Idling**: {r['avoidable_idle_h']:.1f} h of avoidable idling "
                     f"(~${r['avoidable_cost']:.2f} fuel). {TIPS['idling']}")
    lines += ["", "_Score = 75 at fleet-expected risk for your road mix; each doubling of risk costs 25 points._"]
    return "\n".join(lines) + "\n"


def render_html(r: dict) -> str:
    md = render_markdown(r)
    body = []
    in_table = False
    for line in md.splitlines():
        esc = html.escape(line)
        if line.startswith("|"):
            if set(line.replace("|", "").strip()) <= set("-:"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            tag = "th" if not in_table else "td"
            if not in_table:
                body.append("<table>")
                in_table = True
            body.append("<tr>" + "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in cells) + "</tr>")
            continue
        if in_table:
            body.append("</table>")
            in_table = False
        if line.startswith("# "):
            body.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.strip():
            esc = esc.replace("**", "")
            body.append(f"<p>{esc.strip('*_')}</p>")
    if in_table:
        body.append("</table>")
    css = ("body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;color:#191919}"
           "table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:4px 10px}"
           "th{background:#f4f4f4}h1{font-size:1.5rem}")
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(r['driver_id'])}"
            f" coaching report</title><style>{css}</style></head><body>{''.join(body)}</body></html>")


def write_leaderboard_xlsx(path, leaderboard: pd.DataFrame, detection: pd.DataFrame,
                           summary: dict) -> None:
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        leaderboard.to_excel(xw, sheet_name="Leaderboard", index=False)
        detection.to_excel(xw, sheet_name="Event detection QA", index=False)
        pd.DataFrame(list(summary.items()), columns=["metric", "value"]).to_excel(
            xw, sheet_name="Fleet summary", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
            for i, col in enumerate(ws.columns, 1):
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, width + 2), 40)
        ws = xw.book["Leaderboard"]
        hdr = [c.value for c in ws[1]]
        if "score" in hdr:
            j = hdr.index("score") + 1
            for row in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                c = row[0]
                if c.value is None:
                    continue
                color = "C6EFCE" if c.value >= 85 else ("FFEB9C" if c.value >= 65 else "FFC7CE")
                c.fill = PatternFill("solid", fgColor=color)
                c.number_format = "0.0"
