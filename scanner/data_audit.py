"""Data audit: cross-check the data the app decides on against a second source (accuracy goal, 2026-12-26).

Each check compares two independent sources and lists every disagreement with both values. Nothing here ever
"fixes" a value by picking the source that looks better: a mismatch is a bug to trace to its root.

Slice 1 (2026-12-26):
  * nifty_close – NSE's archived index file (what the scan stores in nifty.csv) vs Yahoo's ^NSEI, last 60 sessions
  * sessions    – the stored trading sessions vs NSE's holiday list: a session on a holiday, or a weekday that is
                  neither stored nor a holiday, is a data bug (Diwali Muhurat trading is a real session, noted only)
Slice 2 (2026-12-30):
  * corporate_actions – every split/bonus adjustment the scan applies (NSE's adjusted previous close vs the stored
                  close, `strategy.adjustment_factors`) vs NSE's corporate-action list, last 60 sessions: an adjustment
                  NSE doesn't list, a listed split/bonus the scan missed, or a different ratio is a data bug. A jump on
                  a listed rights issue, demerger or dividend is a real adjustment and is noted only.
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


RATIO_TOL = 0.02            # NSE rounds the adjusted previous close to the tick: 2% covers low-priced stocks


def audit_corporate_actions(hist: pd.DataFrame, actions: list[dict] | None, sessions: int = SESSIONS,
                            tol: float = RATIO_TOL) -> dict:
    from strategy import adjustment_factors
    check = {"name": "corporate_actions", "what": f"Split/bonus adjustments, last {sessions} sessions",
             "source_a": "adjustments the scan applies (NSE's adjusted previous close)",
             "source_b": "NSE corporate-action list (corporates-corporateActions)",
             "tolerance_pct": tol * 100, "compared": 0, "mismatches": [], "notes": []}
    if actions is None or hist is None or len(hist) == 0 or "prev_close" not in hist.columns:
        check.update(status="unavailable",
                     note="NSE corporate-action list unavailable" if actions is None else "no previous closes stored")
        return check
    h = hist.drop_duplicates(["date", "symbol"], keep="last")
    C = h.pivot(index="date", columns="symbol", values="close").sort_index()
    PC = h.pivot(index="date", columns="symbol", values="prev_close").reindex(index=C.index, columns=C.columns)
    C.index = pd.DatetimeIndex(pd.to_datetime(C.index)).normalize()
    PC.index = C.index
    F = adjustment_factors(C, PC).iloc[-sessions:]
    win = F.index
    check["window"] = [win[0].date().isoformat(), win[-1].date().isoformat()]
    first = win[0] if len(C.index) <= sessions else C.index[-sessions - 1]   # day 1 of the window has no factor
    listed, other = {}, {}
    for a in actions:
        d = pd.Timestamp(a["ex_date"]).normalize()
        if a["symbol"] not in C.columns or d <= first or d > win[-1]:
            continue
        (other if a.get("factor") is None else listed)[(a["symbol"], d)] = a
    out, notes = [], []
    for (sym, d), a in sorted(listed.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        pos = C.index.searchsorted(d)
        if d not in C.index or pos == 0 or pd.isna(C.at[d, sym]) or pd.isna(C[sym].iloc[pos - 1]) \
                or pd.isna(PC.at[d, sym]):
            notes.append(f"{sym} {d.date()}: {a['kind']} listed but not traded on the ex-date or the day before")
            continue
        check["compared"] += 1
        f = float(F.at[d, sym])
        base = {"date": d.date().isoformat(), "symbol": sym, "nse": round(a["factor"], 4), "subject": a.get("subject")}
        if f == 1.0:
            out.append({**base, "kind": "missed_action", "applied": 1.0})
        elif abs(f / a["factor"] - 1) > tol:
            out.append({**base, "kind": "ratio", "applied": round(f, 4)})
    jumps = F.where(F != 1.0).stack().dropna()
    for (d, sym), f in jumps.items():
        if (sym, d) in listed:
            continue
        if (sym, d) in other:
            notes.append(f"{sym} {d.date()}: adjusted ×{f:.4f} for a listed {other[(sym, d)].get('subject') or 'action'}")
            continue
        out.append({"date": d.date().isoformat(), "symbol": sym, "kind": "unexplained_adjustment",
                    "applied": round(float(f), 4), "nse": None})
    check["mismatches"] = sorted(out, key=lambda m: (m["date"], m["symbol"]))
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
        bad = "; ".join(f"{c['name']}: " + ", ".join(f"{m['date']} {(m.get('symbol') or '') + ' '}{m['kind']}".replace("  ", " ")
                                                     for m in c["mismatches"][:5])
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
        yahoo: pd.Series | None = None, hist: pd.DataFrame | None = None, actions: list[dict] | None = None) -> dict:
    yahoo = yahoo_nifty() if yahoo is None else yahoo
    checks = [audit_nifty(nifty, yahoo), audit_sessions(session_dates, holidays, today)]
    if hist is not None:
        checks.append(audit_corporate_actions(hist, actions))
    as_of = max(pd.Timestamp(d) for d in session_dates).date().isoformat()
    doc, line = write_audit(path, checks, as_of)
    print(line)
    return doc
