"""Results-date history, collected point in time for a future post-results drift strategy.

Each evening the scan reads NSE's event calendar (next board meeting for financial results per symbol). This keeps
every meeting date ever shown, with the first and last day it was seen, so a later backtest can use only what was
known on each day. Nothing is ever removed: a rescheduled meeting keeps both dates (the old one simply stops being
seen before its day). `days_recorded` lists the days the calendar was actually read, so gaps are visible.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import jsonsafe


def record(path: Path, results: dict[str, dt.date], today: dt.date) -> dict:
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        doc = {}
    events = doc.setdefault("events", {})
    days = doc.setdefault("days_recorded", [])
    if not results:                      # calendar unavailable today: record nothing, not even the day
        return doc
    t = today.isoformat()
    for sym, d in results.items():
        seen = events.setdefault(sym, {}).setdefault(d.isoformat(), [t, t])
        seen[0], seen[1] = min(seen[0], t), max(seen[1], t)
    if t not in days:
        days.append(t)
        days.sort()
    doc["note"] = ("Board meetings for financial results as NSE's event calendar showed them: "
                   "symbol → meeting date → [first seen, last seen]. Collected for research only.")
    jsonsafe.write(path, doc, separators=(",", ":"), sort_keys=True)
    return doc
