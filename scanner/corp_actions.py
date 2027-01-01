"""Splits and bonuses from NSE's corporate-action list, applied to the stored daily prices.

Why (data audit, 2026-12-31): NSE's daily file (sec_bhavdata_full) carries the *raw* previous close on an ex-date,
so the scan's usual test (NSE's adjusted previous close differs from yesterday's close) never fired: all 19 listed
splits/bonuses in the last 60 sessions were left unadjusted (TECHM's 1:1 bonus read as a -51% day, BOSCHLTD's
10→2 split as -95%), which fed fake crashes into every stock strategy, the charts and the paper ledgers.

Now:
  * `refresh` keeps NSE's split/bonus list in docs/data/corporate_actions.json for the whole price-history window
    (one-time backfill in monthly chunks, then the recent window each run; first_seen = the day the app first saw it).
  * `apply_listed` sets the ex-date's previous close to yesterday's close × the listed factor, in memory only (the
    stored history stays as NSE published it), and only where NSE's previous close is unadjusted and the listed ratio
    leaves a possible day (inside NSE's 20% band) or explains the move better than no adjustment (so a moved ex-date
    can't create a fake move; the audit
    then reports it as a missed action). Everything downstream (build_panel, funnel, ledgers, audit) is unchanged.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import pandas as pd

TOL = 0.02          # same as strategy.adjustment_factors: a previous close within 2% of yesterday's is "unadjusted"
BAND = 0.20        # NSE's widest daily price band: an adjusted move inside it is a possible day
CHUNK_DAYS = 30     # NSE's corporate-action API is asked one month at a time


def _iso(d) -> str:
    return pd.Timestamp(d).date().isoformat()


def _chunks(start: dt.date, end: dt.date, backward: bool = False):
    """[start, end] in pieces of at most CHUNK_DAYS + 1 days; newest first when backward."""
    out, s = [], start
    while s <= end:
        e = min(end, s + dt.timedelta(days=CHUNK_DAYS))
        out.append((s, e))
        s = e + dt.timedelta(days=1)
    return out[::-1] if backward else out


def _merge(stored: dict, fetched: list[dict], today: dt.date) -> None:
    for a in fetched:
        if a.get("factor") is None:
            continue
        key = f"{a['symbol']}|{_iso(a['ex_date'])}|{a['kind']}"
        row = stored.get(key)
        if row is None:
            stored[key] = {"symbol": a["symbol"], "ex_date": _iso(a["ex_date"]), "kind": a["kind"],
                           "factor": a["factor"], "subject": a.get("subject"), "first_seen": today.isoformat()}
        else:
            row.update(factor=a["factor"], subject=a.get("subject"))


def refresh(nse, path: Path, start: dt.date, end: dt.date, recent_from: dt.date, today: dt.date) -> list[dict]:
    """Update the stored list and return its split/bonus actions with ex-dates in [start, end] that it covers,
    as [{symbol, ex_date (date), kind, factor, subject}]. Never raises on NSE refusing; never drops stored rows."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        doc = {}
    stored = {f"{a['symbol']}|{a['ex_date']}|{a['kind']}": a for a in doc.get("actions", [])}
    cov = doc.get("covered")
    c0, c1 = (dt.date.fromisoformat(cov[0]), dt.date.fromisoformat(cov[1])) if cov else (None, None)

    # the recent window every run (late announcements, revisions); extends coverage only if contiguous
    lo = recent_from if c1 is None else min(recent_from, c1 + dt.timedelta(days=1))
    ok = True
    for s, e in _chunks(lo, end):
        got = nse.corporate_actions(s, e)
        if got is None:
            ok = False
            break
        _merge(stored, got, today)
    if ok:
        if c0 is None or c0 > lo:
            c0 = lo
        c1 = end if c1 is None else max(c1, end)
    # one-time backfill back to the start of the price history, newest chunk first; stops at the first refusal
    if c0 is not None and c0 > start:
        for s, e in _chunks(start, c0 - dt.timedelta(days=1), backward=True):
            got = nse.corporate_actions(s, e)
            if got is None:
                break
            _merge(stored, got, today)
            c0 = s
    if c0 is not None and c1 is not None:
        doc = {"what": "NSE's split/bonus list (corporates-corporateActions), kept point in time for the price "
                       "history window; applied where NSE's daily file carries a raw previous close",
               "covered": [c0.isoformat(), c1.isoformat()],
               "actions": sorted(stored.values(), key=lambda a: (a["ex_date"], a["symbol"]))}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1))
    else:
        return []
    out = []
    for a in doc["actions"]:
        ex = dt.date.fromisoformat(a["ex_date"])
        if max(start, c0) <= ex <= min(end, c1) and a.get("factor"):
            out.append({**a, "ex_date": ex})
    return out


def combine_listed(actions: list[dict] | None) -> list[dict]:
    """One row per (symbol, ex-date) with the product of its listed split/bonus factors.
    NSE lists a split and a bonus that go ex on the same day as two rows (BOSCHLTD 2026-12-23: 10→2 split and 3:1
    bonus, ×0.2 × 0.25 = ×0.05); keeping only one of them left a fake -76% day (data audit, 2027-01-01). A row whose
    kinds already cover another row's (a 'split+bonus' row next to its 'split' row) is not counted twice."""
    groups: dict = {}
    for a in actions or []:
        if not a.get("factor"):
            continue
        groups.setdefault((a["symbol"], pd.Timestamp(a["ex_date"]).date()), []).append(a)
    out = []
    for (sym, d), rows in groups.items():
        parts = [set(str(r.get("kind", "")).split("+")) for r in rows]
        keep = [r for i, r in enumerate(rows)
                if not any(j != i and (parts[i] < parts[j] or (parts[i] == parts[j] and j < i))
                           for j in range(len(rows)))]
        if len(keep) == 1:
            out.append(keep[0])
            continue
        kinds = sorted({k for r in keep for k in str(r.get("kind", "")).split("+")}, key=lambda k: (k != "split", k))
        f = 1.0
        for r in keep:
            f *= r["factor"]
        out.append({**keep[0], "kind": "+".join(kinds), "factor": round(f, 10),
                    "subject": " · ".join(str(r.get("subject") or r.get("kind")) for r in keep)})
    return out


def apply_listed(hist: pd.DataFrame, actions: list[dict] | None):
    """(hist with listed factors put into the ex-date's previous close, applied, skipped). In memory only.
    applied: [{symbol, ex_date, factor}] taken from NSE's list; skipped: listed actions the prices reject.
    Adds a boolean column `pc_from_list` marking the rows changed (the audit notes them)."""
    if not actions or hist is None or len(hist) == 0 or "prev_close" not in hist.columns:
        return hist, [], []
    h = hist.drop_duplicates(["date", "symbol"], keep="last").copy()
    h["_d"] = pd.to_datetime(h["date"]).dt.normalize()
    C = h.pivot(index="_d", columns="symbol", values="close").sort_index()
    PC = h.pivot(index="_d", columns="symbol", values="prev_close").reindex(index=C.index, columns=C.columns)
    prev = C.shift(1)
    applied, skipped, fix = [], [], {}
    for a in sorted(combine_listed(actions), key=lambda a: (pd.Timestamp(a["ex_date"]), a["symbol"])):
        f, sym, d = a.get("factor"), a["symbol"], pd.Timestamp(a["ex_date"]).normalize()
        if not f or sym not in C.columns or d not in C.index:
            continue
        c, p, pc = C.at[d, sym], prev.at[d, sym], PC.at[d, sym]
        if not (c > 0 and p > 0 and pc > 0) or abs(pc / p - 1) > TOL:
            continue                                     # not traded either side, or NSE already adjusted it
        if abs(c / (p * f) - 1) <= BAND or abs(math.log(c / (p * f))) < abs(math.log(c / p)):
            fix[(d, sym)] = p * f
            applied.append({"symbol": sym, "ex_date": d.date().isoformat(), "factor": f})
        else:
            skipped.append({"symbol": sym, "ex_date": d.date().isoformat(), "factor": f,
                            "move_pct": round((c / p - 1) * 100, 2)})
    if not fix:
        return hist, applied, skipped
    out = hist.copy()
    keys = list(zip(pd.to_datetime(out["date"]).dt.normalize(), out["symbol"]))
    new = [fix.get(k) for k in keys]
    mask = pd.Series([v is not None for v in new], index=out.index)
    out.loc[mask, "prev_close"] = [v for v in new if v is not None]
    out["pc_from_list"] = mask.values
    return out, applied, skipped


def with_listed_actions(nse, hist: pd.DataFrame, path: Path, today: dt.date, recent: int = 60) -> pd.DataFrame:
    """Splits/bonuses from NSE's corporate-action list put into the ex-date's previous close (in memory; the stored
    history stays raw): NSE's daily file carries a raw previous close on ex-dates (data audit, 2026-12-31)."""
    try:
        days = sorted(pd.to_datetime(hist["date"].unique()))
        listed = refresh(nse, path, days[0].date(), days[-1].date(),
                         recent_from=days[max(0, len(days) - recent - 1)].date(), today=today)
        hist, applied, skipped = apply_listed(hist, listed)
        print(f"Corporate actions: {len(listed)} listed splits/bonuses, {len(applied)} applied from NSE's list"
              + (f", {len(skipped)} rejected by the prices: " + ", ".join(f"{s['symbol']} {s['ex_date']}"
                                                                    for s in skipped[:5]) if skipped else ""))
    except Exception as e:                      # noqa: BLE001
        print("WARNING: corporate-action list not applied:", type(e).__name__, e)
    return hist
