"""Data audit: cross-check the data the app decides on against a second source (accuracy goal, 2026-12-26).

Each check compares two independent sources and lists every disagreement with both values. Nothing here ever
"fixes" a value by picking the source that looks better: a mismatch is a bug to trace to its root.

Slice 1 (2026-12-26):
  * nifty_close – NSE's archived index file (what the scan stores in nifty.csv) vs Yahoo's ^NSEI, last 60 sessions
  * sessions    – the stored trading sessions vs NSE's holiday list: a session on a holiday, or a weekday that is
                  neither stored nor a holiday, is a data bug (Diwali Muhurat trading is a real session, noted only)
Output: docs/data/data_audit.json and one line in the scan log.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

import jsonsafe

SESSIONS = 60
NIFTY_TOL = 0.0001          # 0.01% (~2.6 points at 26,000): both sources publish the official close to 2 decimals
MUHURAT_WORDS = ("laxmi pujan", "lakshmi pujan", "muhurat")


def _clean(s: pd.Series) -> pd.Series:
    if s is None or len(s) == 0:
        return pd.Series(dtype=float)
    s = pd.to_numeric(pd.Series(s), errors="coerce").dropna()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def audit_nifty(nse: pd.Series, yahoo: pd.Series, sessions: int = SESSIONS, tol: float = NIFTY_TOL) -> dict:
    nse, yahoo = _clean(nse), _clean(yahoo)
    check = {"name": "nifty_close", "what": f"Nifty 50 close, last {sessions} NSE sessions",
             "source_a": "NSE archived index file (ind_close_all)", "source_b": "Yahoo Finance ^NSEI",
             "tolerance_pct": tol * 100, "compared": 0, "mismatches": []}
    if nse.empty or yahoo.empty:
        check.update(status="unavailable", note="NSE closes missing" if nse.empty else "Yahoo unreachable or empty")
        return check
    win = nse.iloc[-sessions:]
    lo, hi = win.index[0], win.index[-1]
    check["window"] = [lo.date().isoformat(), hi.date().isoformat()]
    yw = yahoo[(yahoo.index >= lo) & (yahoo.index <= hi)]
    out = []
    for d, a in win.items():
        if d not in yw.index:
            out.append({"date": d.date().isoformat(), "kind": "missing_in_yahoo", "nse": float(a), "yahoo": None})
            continue
        b = float(yw[d])
        check["compared"] += 1
        if abs(b - a) > tol * abs(a):
            out.append({"date": d.date().isoformat(), "kind": "value", "nse": float(a), "yahoo": round(b, 2),
                        "diff": round(b - a, 2)})
    for d, b in yw.items():
        if d not in win.index:
            out.append({"date": d.date().isoformat(), "kind": "missing_in_nse", "nse": None, "yahoo": round(float(b), 2)})
    check["mismatches"] = sorted(out, key=lambda m: m["date"])
    check["status"] = "mismatch" if out else "ok"
    return check


def audit_sessions(stored, holidays: dict[dt.date, str], today: dt.date, sessions: int = SESSIONS) -> dict:
    days = sorted({pd.Timestamp(d).normalize().date() for d in stored})[-sessions:]
    check = {"name": "sessions", "what": f"Trading sessions stored, last {sessions}",
             "source_a": "sessions in the scan's price history", "source_b": "NSE holiday list (holiday-master)",
             "compared": 0, "mismatches": [], "notes": []}
    if not holidays or not days:
        check.update(status="unavailable", note="NSE holiday list unavailable" if not holidays else "no sessions")
        return check
    years = {d.year for d in holidays}           # NSE publishes the current year only: check those years
    have = set(days)
    out, notes = [], []
    for d in days:
        if d.year not in years:
            continue
        check["compared"] += 1
        if d in holidays:
            name = holidays[d]
            if any(w in name.lower() for w in MUHURAT_WORDS):
                notes.append(f"{d.isoformat()}: Muhurat trading session on {name} (a real session)")
            else:
                out.append({"date": d.isoformat(), "kind": "session_on_holiday", "holiday": name})
    d = days[0]
    while d < today:                             # today's file may not be published yet: not a gap
        if d.weekday() < 5 and d.year in years and d not in have and d not in holidays:
            out.append({"date": d.isoformat(), "kind": "missing_session"})
        d += dt.timedelta(days=1)
    check["window"] = [days[0].isoformat(), days[-1].isoformat()]
    check["mismatches"] = sorted(out, key=lambda m: m["date"])
    check["notes"] = notes
    check["status"] = "mismatch" if out else "ok"
    return check


def write_audit(path: Path, checks: list[dict], as_of: str) -> tuple[dict, str]:
    n = sum(len(c.get("mismatches", [])) for c in checks)
    if n:
        status = "mismatch"
    elif any(c.get("status") == "unavailable" for c in checks):
        status = "incomplete"
    else:
        status = "ok"
    doc = {"as_of": as_of, "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "status": status, "mismatch_count": n, "checks": checks,
           "note": "Cross-checks against a second source. A mismatch is a data bug to trace; values are never "
                   "auto-corrected by picking the source that looks better."}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    jsonsafe.write(path, doc, indent=1)
    if n:
        bad = "; ".join(f"{c['name']}: " + ", ".join(f"{m['date']} {m['kind']}" for m in c["mismatches"][:5])
                        for c in checks if c.get("mismatches"))
        line = f"Data audit {as_of}: {n} mismatch{'es' if n > 1 else ''} – {bad}"
    else:
        parts = ", ".join(f"{c['name']} {c.get('compared', 0) if c.get('status') == 'ok' else c.get('status')}"
                          for c in checks)
        line = f"Data audit {as_of}: " + ("all match" if status == "ok" else "incomplete") + f" ({parts})"
    return doc, line


def yahoo_nifty(period: str = "6mo") -> pd.Series:
    """Yahoo's ^NSEI daily closes (unadjusted; an index has no corporate actions). Empty on failure."""
    try:
        import yfinance as yf
        y = yf.download("^NSEI", period=period, interval="1d", progress=False, auto_adjust=False, threads=False)
        col = y["Close"]
        col = col.iloc[:, 0] if isinstance(col, pd.DataFrame) else col
        return col.dropna()
    except Exception as e:                       # noqa: BLE001
        print("Data audit: Yahoo ^NSEI unavailable:", type(e).__name__)
        return pd.Series(dtype=float)


def run(path: Path, nifty: pd.Series, session_dates, holidays: dict[dt.date, str], today: dt.date,
        yahoo: pd.Series | None = None) -> dict:
    yahoo = yahoo_nifty() if yahoo is None else yahoo
    checks = [audit_nifty(nifty, yahoo), audit_sessions(session_dates, holidays, today)]
    as_of = max(pd.Timestamp(d) for d in session_dates).date().isoformat()
    doc, line = write_audit(path, checks, as_of)
    print(line)
    return doc
