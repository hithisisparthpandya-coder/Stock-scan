"""Global asset prices in rupees (Yahoo Finance daily closes), for the asset-allocation strategies.

Every series is converted to INR with USDINR, because that is what an Indian investor actually earns
(a US fund bought through an international fund-of-funds or the overseas remittance route moves with the
rupee too). Indices are price-only (no dividends), which understates buy-and-hold by roughly 1–2% a year;
ETFs use adjusted closes (dividends included). CASH is a synthetic liquid fund at 6% a year.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

# column → (Yahoo ticker, priced in USD?, what an Indian investor can buy for it)
ASSETS = {
    "NIFTY": ("^NSEI", False, "Nifty 50 index fund / NIFTYBEES"),
    "SP500": ("^GSPC", True, "S&P 500 fund-of-fund (e.g. Motilal Oswal S&P 500 Index Fund) or US ETF via LRS"),
    "NASDAQ100": ("^NDX", True, "Nasdaq 100 fund-of-fund / MON100 ETF"),
    "GOLD": ("GC=F", True, "Gold ETF / gold fund-of-fund (GOLDBEES)"),
    "USBOND": ("IEF", True, "US 7–10y Treasury ETF via LRS (no Indian fund tracks it closely)"),
    "BTC": ("BTC-USD", True, "Bitcoin on an Indian exchange (30% tax + 1% TDS)"),
    "ETH": ("ETH-USD", True, "Ether on an Indian exchange (30% tax + 1% TDS)"),
}
# NSE sector indices (already in rupees) → (Yahoo ticker, sector name). Ten, as in Faber's sector study, fixed before any
# test: every long-running NSE sector index an ETF tracks. Left out: Financial Services (mostly the same banks as
# Nifty Bank) and Media (no fund tracks it, and Yahoo has no history).
SECTORS = {
    "SEC_AUTO": ("^CNXAUTO", "Auto"),
    "SEC_BANK": ("^NSEBANK", "Bank"),
    "SEC_ENERGY": ("^CNXENERGY", "Energy"),
    "SEC_FMCG": ("^CNXFMCG", "FMCG"),
    "SEC_INFRA": ("^CNXINFRA", "Infrastructure"),
    "SEC_IT": ("^CNXIT", "IT"),
    "SEC_METAL": ("^CNXMETAL", "Metal"),
    "SEC_PHARMA": ("^CNXPHARMA", "Pharma"),
    "SEC_PSUBANK": ("^CNXPSUBANK", "PSU Bank"),
    "SEC_REALTY": ("^CNXREALTY", "Realty"),
}
SECTOR_STALE_DAYS = 10      # a sector feed silent for longer counts as missing, not as a flat price
FX = "USDINR=X"
CASH_YIELD = 0.06
CRYPTO = {"BTC", "ETH"}


def fetch(start: str = "2005-01-01", cache: Path | None = None) -> pd.DataFrame | None:
    """Daily INR closes for ASSETS, SECTORS + CASH. Falls back to the cached copy if Yahoo is unreachable."""
    try:
        import yfinance as yf
        tick = [t for t, _, _ in ASSETS.values()] + [FX] + [t for t, _ in SECTORS.values()]
        # threads=False: yfinance's shared sqlite cache can fail with "database is locked" in parallel
        raw = yf.download(tick, start=start, auto_adjust=True, progress=False, threads=False)["Close"]
        for t in tick:                       # retry any ticker that came back empty, one at a time
            if t not in raw or raw[t].notna().sum() < 100:
                try:
                    h = yf.Ticker(t).history(start=start, auto_adjust=True)["Close"]
                    h.index = h.index.tz_localize(None).normalize()
                    raw = raw.reindex(raw.index.union(h.index))
                    raw[t] = h.reindex(raw.index)
                    print(f"Global assets: retried {t} ({h.notna().sum()} days)")
                except Exception as e:
                    print(f"Global assets: {t} unavailable ({type(e).__name__})")
        raw = raw.dropna(how="all")
        fx = raw[FX].ffill()
        out = {}
        for col, (t, usd, _) in ASSETS.items():
            if t in raw:
                s = raw[t].ffill()
                out[col] = s * fx if usd else s
        for col, (t, _) in SECTORS.items():
            if t in raw:
                out[col] = raw[t].ffill(limit=SECTOR_STALE_DAYS)
        df = pd.DataFrame(out)
        df = df[df.index.dayofweek < 5].dropna(how="all")
        if len(df) < 500 or df["NIFTY"].notna().sum() < 500:
            raise ValueError(f"too little data ({len(df)} rows)")
        df["CASH"] = cash_series(df.index)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache)
        print(f"Global assets: {len(df)} days, {df.index[0].date()} → {df.index[-1].date()}, "
              + ", ".join(f"{c} from {df[c].first_valid_index().date()}" for c in df.columns if df[c].notna().any()))
        return df
    except Exception as e:
        print(f"Global asset download failed: {type(e).__name__}: {e}")
        if cache is not None and cache.exists():
            df = pd.read_csv(cache, index_col=0, parse_dates=True)
            print(f"Using cached global assets to {df.index[-1].date()}")
            return df
        return None


def cash_series(idx: pd.DatetimeIndex, yearly: float = CASH_YIELD) -> pd.Series:
    days = (idx - idx[0]).days.values
    return pd.Series(100 * (1 + yearly) ** (days / 365.25), index=idx)


def demo_assets(years: float = 12.0, seed: int = 5) -> pd.DataFrame:
    """Synthetic INR asset prices for tests and the demo lab."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-11-13", periods=int(252 * years))
    spec = {"NIFTY": (0.11, 0.18), "SP500": (0.12, 0.17), "NASDAQ100": (0.15, 0.24), "GOLD": (0.09, 0.15),
            "USBOND": (0.05, 0.07), "BTC": (0.50, 0.75), "ETH": (0.40, 0.95)}
    out = {}
    for k, (mu, sig) in spec.items():
        r = rng.normal(mu / 252 - sig ** 2 / 504, sig / np.sqrt(252), len(idx))
        s = pd.Series(100 * np.exp(np.cumsum(r)), index=idx)
        if k in CRYPTO:
            s.iloc[: len(idx) // 3] = np.nan          # crypto history starts later
        out[k] = s
    for k in SECTORS:
        out[k] = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.10 / 252 - 0.24 ** 2 / 504, 0.24 / np.sqrt(252), len(idx)))), index=idx)
    df = pd.DataFrame(out)
    df["CASH"] = cash_series(idx)
    # Nifty 50 P/E on each month's last day: around 20, higher after Nifty has run up (own generator: the prices above stay as they were)
    n = df["NIFTY"]
    pe = 20 * n / n.rolling(750, min_periods=1).mean() * np.exp(np.random.default_rng(seed + 1).normal(0, .05, len(idx)))
    df["NIFTY_PE"] = pe.where(pd.Series(idx.to_period("M"), index=idx).ne(pd.Series(idx.to_period("M"), index=idx).shift(-1)))
    return df
