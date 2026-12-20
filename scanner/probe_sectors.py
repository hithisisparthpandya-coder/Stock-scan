"""Throwaway probe: which sector indices does NSE's daily index file carry, and what does Yahoo have?"""
import datetime as dt, io, sys
import pandas as pd
from nse import NSE, ARCHIVES
n = NSE()
KEY = ("auto", "bank", "energy", "financ", "fmcg", " it", "media", "metal", "pharma", "realty", "infra", "health", "oil", "consumer", "pvt", "private")
for d in ["2012-01-31","2013-06-28","2014-12-31","2015-01-30","2015-10-30","2015-11-30","2016-06-30","2018-06-29","2021-01-29","2024-07-31","2026-11-30","2026-12-18"]:
    x = dt.date.fromisoformat(d)
    r = n.get(f"{ARCHIVES}/content/indices/ind_close_all_{x:%d%m%Y}.csv", tries=2)
    if r is None: print(d, "NONE"); continue
    df = pd.read_csv(io.BytesIO(r.content)); df.columns = [c.strip() for c in df.columns]
    print(d, len(df), list(df.columns)[:6])
    for _, row in df.iterrows():
        nm = str(row["Index Name"])
        if any(k in nm.lower() for k in KEY): print("   ", repr(nm), row.get("Index Date"), row["Closing Index Value"])
import yfinance as yf
for t in ["^NSEBANK","^CNXIT","^CNXPHARMA","^CNXFMCG","^CNXAUTO","^CNXMETAL","^CNXREALTY","^CNXMEDIA","^CNXPSUBANK","^CNXENERGY","^CNXINFRA","NIFTY_FIN_SERVICE.NS"]:
    try:
        h = yf.Ticker(t).history(start="2005-01-01")["Close"].dropna(); h.index = h.index.tz_localize(None).normalize()
        m = h.groupby(h.index.to_period("M")).size()
        print(t, len(h), h.index[0].date(), h.index[-1].date(), "thin months since 2015:", [str(k) for k, v in m["2015":].items() if v < 12][:12],
              {k: round(float(h.asof(pd.Timestamp(k))), 1) for k in ("2015-01-30","2018-06-29","2026-11-30")})
    except Exception as e: print(t, type(e).__name__, e)
