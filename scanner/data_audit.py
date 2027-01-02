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
Slice 2b (2026-12-31):
  * stock_close – stored NSE bhavcopy closes vs Yahoo's .NS closes for a rotating sample of 50 stocks (chosen by
                  date alone; the whole universe every ~10 days), last 20 sessions, from each stock's last split/bonus
                  adjustment on (Yahoo's Close is split-adjusted). Off by >0.1% (or a 5-paise tick), or a traded day
                  Yahoo has that the store lacks, is a data bug; a day or symbol Yahoo lacks is noted only.
Slice 2d (2027-01-02):
  * stock_close – a day Yahoo has and the store lacks is noted, not flagged, when NSE's own file shows the stock
                  traded outside EQ that day (BE/BZ trade-for-trade; the scan keeps EQ only). The parsers record
                  those symbols per day (cache series.csv.gz); a day without that record stays a mismatch.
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
    from_list = (h.pivot(index="date", columns="symbol", values="pc_from_list").fillna(False).astype(bool)
                 if "pc_from_list" in h.columns else pd.DataFrame(index=C.index))
    from_list.index = pd.DatetimeIndex(pd.to_datetime(from_list.index)).normalize()
    win = F.index
    check["window"] = [win[0].date().isoformat(), win[-1].date().isoformat()]
    first = win[0] if len(C.index) <= sessions else C.index[-sessions - 1]   # day 1 of the window has no factor
    from corp_actions import combine_listed
    listed, other = {}, {}
    for a in combine_listed(actions) + [a for a in actions if a.get("factor") is None]:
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
            continue
        if sym in from_list.columns and bool(from_list.at[d, sym]):
            notes.append(f"{sym} {d.date()}: ×{f:.4f} taken from NSE's list (the daily file's previous close was raw)")
        if abs(f / a["factor"] - 1) > tol:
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


STOCK_SESSIONS = 20         # last 20 sessions of each sampled stock
STOCK_SAMPLE = 50           # stocks per day; the sample rotates so the whole universe is covered every ~10 days
STOCK_TOL = 0.001           # 0.1%: both should carry NSE's official closing price
STOCK_TICK = 0.05           # ...or one 5-paise tick, whichever is larger (rounding on very low-priced stocks)


def sample_symbols(symbols, as_of: dt.date, n: int = STOCK_SAMPLE) -> list[str]:
    """A fixed-size block of the universe chosen by date alone (never by results): symbols in a stable hashed order,
    the block moving by n each calendar day, so every symbol is checked once per cycle of ceil(len/n) days."""
    import hashlib
    syms = sorted(set(symbols), key=lambda s: (hashlib.sha1(s.encode()).hexdigest(), s))
    if len(syms) <= n:
        return syms
    start = (as_of.toordinal() * n) % len(syms)
    return [syms[(start + i) % len(syms)] for i in range(n)]


def audit_stock_closes(hist: pd.DataFrame, yahoo: dict, sessions: int = STOCK_SESSIONS, tol: float = STOCK_TOL,
                       tick: float = STOCK_TICK, series: pd.DataFrame | None = None) -> dict:
    """Stored NSE closes vs Yahoo's .NS closes. Yahoo's Close (auto_adjust off) is still split-adjusted, so each stock
    is compared only from the scan's last split/bonus adjustment on; earlier days would differ by design.
    `series` (date, symbol, series) records who traded outside EQ in NSE's own file that day: a day Yahoo has and the
    store lacks is then noted (the scan keeps EQ only), not flagged; without a record for that day it stays a mismatch."""
    from strategy import adjustment_factors
    check = {"name": "stock_close", "what": f"Stock closes, last {sessions} sessions, a rotating sample",
             "source_a": "NSE bhavcopy close (stored)", "source_b": "Yahoo Finance .NS close",
             "tolerance_pct": tol * 100, "tolerance_abs": tick, "symbols": 0, "compared": 0,
             "mismatches": [], "notes": [], "other_series_days": 0}
    moved = {}
    if series is not None and len(series):
        for d, sym, ser in zip(pd.to_datetime(series["date"]).dt.normalize(), series["symbol"].astype(str),
                               series["series"].astype(str)):
            moved[(d, sym)] = ser
    if not yahoo or hist is None or len(hist) == 0:
        check.update(status="unavailable", note="Yahoo unreachable or empty" if not yahoo else "no closes stored")
        return check
    h = hist.drop_duplicates(["date", "symbol"], keep="last")
    C = h.pivot(index="date", columns="symbol", values="close").sort_index()
    C.index = pd.DatetimeIndex(pd.to_datetime(C.index)).normalize()
    if "prev_close" in h.columns:
        PC = h.pivot(index="date", columns="symbol", values="prev_close")
        PC.index = pd.DatetimeIndex(pd.to_datetime(PC.index)).normalize()
        F = adjustment_factors(C, PC.reindex(index=C.index, columns=C.columns))
    else:
        F = pd.DataFrame(1.0, index=C.index, columns=C.columns)
    win = C.index[-sessions:]
    lo, hi = win[0], win[-1]
    check["window"] = [lo.date().isoformat(), hi.date().isoformat()]
    out, notes = [], []
    for sym in sorted(yahoo):
        if sym not in C.columns:
            continue
        y = yahoo[sym]
        if y is None or len(y) == 0 or "Close" not in y:
            notes.append(f"{sym}: not on Yahoo")
            continue
        y = y.copy()
        idx = pd.DatetimeIndex(y.index)
        y.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
        y = y[~y.index.duplicated(keep="last")]
        adj = F[sym][F[sym] != 1.0].index
        start = max(lo, adj[-1]) if len(adj) else lo
        a = C[sym][(C.index >= start) & (C.index <= hi)].dropna()
        yc = pd.to_numeric(y["Close"], errors="coerce")
        yv = pd.to_numeric(y["Volume"], errors="coerce") if "Volume" in y else pd.Series(1.0, index=y.index)
        yw = yc[(yc.index >= start) & (yc.index <= hi)].dropna()
        check["symbols"] += 1
        lacking = []
        for d, v in a.items():
            if d not in yw.index:
                lacking.append(d.date().isoformat())
                continue
            b = float(yw[d])
            check["compared"] += 1
            if abs(b - v) > max(tol * abs(v), tick) + 1e-9:
                out.append({"date": d.date().isoformat(), "symbol": sym, "kind": "value", "nse": float(v),
                            "yahoo": round(b, 2), "diff_pct": round((b / v - 1) * 100, 3)})
        if lacking:
            notes.append(f"{sym}: Yahoo lacks {len(lacking)} session(s) ({', '.join(lacking[:3])})")
        elsewhere = {}
        for d, b in yw.items():
            if d not in a.index and float(yv.get(d, 0) or 0) > 0:
                if (d, sym) in moved:
                    elsewhere.setdefault(moved[(d, sym)], []).append(d.date().isoformat())
                    continue
                out.append({"date": d.date().isoformat(), "symbol": sym, "kind": "missing_in_nse", "nse": None,
                            "yahoo": round(float(b), 2)})
        for ser, ds in sorted(elsewhere.items()):
            check["other_series_days"] += len(ds)
            notes.append(f"{sym}: traded in the {ser} series on {len(ds)} session(s) ({', '.join(ds[:3])}"
                         f"{'…' if len(ds) > 3 else ''}); not stored, the scan keeps EQ only")
    if not check["symbols"]:
        check.update(status="unavailable", note="no sampled stock on Yahoo", notes=notes)
        return check
    check["mismatches"] = sorted(out, key=lambda m: (m["date"], m["symbol"]))
    check["notes"] = notes
    check["status"] = "mismatch" if out else "ok"
    return check


def yahoo_stocks(symbols: list[str], period: str = "2mo") -> dict:
    """Yahoo's .NS daily bars (auto_adjust off) for each symbol: {symbol: DataFrame with Close, Volume}. Threaded
    downloads can drop tickers, so missing ones get one unthreaded retry. {} on failure."""
    def fetch(syms, threads):
        import yfinance as yf
        tick = [s + ".NS" for s in syms]
        y = yf.download(tick, period=period, interval="1d", group_by="ticker", progress=False, auto_adjust=False,
                        threads=threads)
        got = {}
        for s, t in zip(syms, tick):
            try:
                df = y[t].dropna(subset=["Close"])
            except KeyError:
                continue
            if len(df):
                got[s] = df[["Close", "Volume"]]
        return got
    try:
        got = fetch(symbols, True)
        lost = [s for s in symbols if s not in got]
        if lost and got:
            got.update(fetch(lost, False))
        if not got:
            return {}
        return {s: got.get(s, pd.DataFrame()) for s in symbols}
    except Exception as e:                       # noqa: BLE001
        print("Data audit: Yahoo stock closes unavailable:", type(e).__name__)
        return {}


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
        yahoo: pd.Series | None = None, hist: pd.DataFrame | None = None, actions: list[dict] | None = None,
        stock_yahoo: dict | None = None, series: pd.DataFrame | None = None) -> dict:
    yahoo = yahoo_nifty() if yahoo is None else yahoo
    checks = [audit_nifty(nifty, yahoo), audit_sessions(session_dates, holidays, today)]
    as_of = max(pd.Timestamp(d) for d in session_dates).date().isoformat()
    if hist is not None:
        checks.append(audit_corporate_actions(hist, actions))
        if stock_yahoo is None:
            stock_yahoo = yahoo_stocks(sample_symbols(hist["symbol"].unique(), dt.date.fromisoformat(as_of)))
        checks.append(audit_stock_closes(hist, stock_yahoo, series=series))
    doc, line = write_audit(path, checks, as_of)
    print(line)
    return doc
