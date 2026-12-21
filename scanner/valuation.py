"""Nifty 50 P/E as NSE published it, for the valuation-timing strategy.

NSE's daily index file (ind_close_all_DDMMYYYY.csv in its archive) carries each index's P/E, P/B and dividend yield
for that day. The archived files are the ones published on the day, so a month-end P/E read from them is what an
investor could have seen then (point in time). The archive has them from 2012; older dates return nothing.
NSE moved Nifty P/E from standalone to consolidated earnings in 2021: the published series is used as it is,
because that is what the bands would have been read against at the time.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {"nifty 50", "cnx nifty", "s&p cnx nifty"}
GIVE_UP_DAYS = 45          # a finished month still without a file this long after it ended is recorded as missing


def parse_index_file(content: bytes) -> tuple[pd.Timestamp, float] | None:
    """(the file's own trade date, Nifty 50 P/E) or None when the file has no usable Nifty 50 P/E."""
    try:
        df = pd.read_csv(io.BytesIO(content))
        df.columns = [c.strip() for c in df.columns]
        row = df[df["Index Name"].astype(str).str.strip().str.lower().isin(NAMES)]
        if row.empty or "P/E" not in row:
            return None
        pe = pd.to_numeric(row["P/E"].iloc[0], errors="coerce")
        d = pd.to_datetime(str(row["Index Date"].iloc[0]).strip(), dayfirst=True, errors="coerce")
        if pd.isna(pe) or pd.isna(d) or pe <= 0:
            return None
        return d.normalize(), float(pe)
    except Exception:
        return None


def _latest_in(nse, days) -> tuple[pd.Timestamp, float] | None:
    from nse import ARCHIVES
    for d in days:
        r = nse.get(f"{ARCHIVES}/content/indices/ind_close_all_{d:%d%m%Y}.csv", tries=2)
        got = parse_index_file(r.content) if r is not None else None
        if got and got[0].to_period("M") == d.to_period("M") and got[0] <= d:
            return got
    return None


def nifty_pe_history(nse, cache: Path, start: str, today: pd.Timestamp) -> pd.Series:
    """Nifty 50 P/E: the last published value of each finished month from `start`, plus the latest one of the
    month in progress (files before today only). Finished months are cached in `cache` (CSV), including months
    given up on, so a weekly or daily run only asks NSE for what's new."""
    today = pd.Timestamp(today).normalize()
    cur = today.to_period("M")
    rows = {}
    if cache.exists():
        try:
            c = pd.read_csv(cache, dtype={"month": str})
            rows = {m: (d, pe) for m, d, pe in zip(c["month"], c["date"], c["pe"])}
        except Exception:
            rows = {}
    changed = False
    for m in pd.period_range(start, cur - 1, freq="M"):
        if str(m) in rows:
            continue
        days = pd.bdate_range(m.start_time, m.end_time.normalize())[::-1][:7]
        got = _latest_in(nse, days)
        if got:
            rows[str(m)] = (got[0].date().isoformat(), got[1])
            changed = True
        elif (today - m.end_time.normalize()).days > GIVE_UP_DAYS:
            rows[str(m)] = ("", np.nan)
            changed = True
    if changed:
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([(m, d, pe) for m, (d, pe) in sorted(rows.items())], columns=["month", "date", "pe"]).to_csv(cache, index=False)
    out = {pd.Timestamp(d): float(pe) for m, (d, pe) in rows.items()
           if pd.Period(m, freq="M") >= pd.Period(start, freq="M") and isinstance(d, str) and d and pd.notna(pe)}
    got = _latest_in(nse, pd.bdate_range(cur.start_time, today - pd.Timedelta(days=1))[::-1])
    if got:
        out[got[0]] = got[1]
    return pd.Series(out, dtype=float).sort_index()


def with_pe(A: pd.DataFrame | None, pe: pd.Series | None) -> pd.DataFrame | None:
    """`A` plus a NIFTY_PE column: each P/E on the assets' last day on or before its date in the same month."""
    if A is None or pe is None or not len(pe):
        return A
    B = A.copy()
    B["NIFTY_PE"] = np.nan
    per = A.index.to_period("M")
    for d, v in pe.items():
        at = A.index[(A.index <= d) & (per == d.to_period("M"))]
        if len(at):
            B.loc[at[-1], "NIFTY_PE"] = v
    return B
