"""Throwaway probe: do NSE's archived daily index files carry Nifty 50 P/E, P/B and dividend yield as published that day?"""
import datetime as dt, io
import pandas as pd
from nse import NSE, ARCHIVES
n = NSE()
for d in ["2004-05-17","2006-01-02","2008-01-08","2008-10-27","2009-03-09","2010-11-05","2012-06-29","2013-08-28","2015-03-03",
          "2016-02-29","2018-01-29","2019-12-31","2020-03-23","2021-03-31","2021-04-01","2021-04-05","2021-10-18","2022-06-17",
          "2024-06-28","2025-03-28","2026-11-30","2026-12-18"]:
    x = dt.date.fromisoformat(d)
    r = n.get(f"{ARCHIVES}/content/indices/ind_close_all_{x:%d%m%Y}.csv", tries=2)
    if r is None: print(d, "NONE"); continue
    try:
        df = pd.read_csv(io.BytesIO(r.content)); df.columns = [c.strip() for c in df.columns]
        row = df[df["Index Name"].astype(str).str.strip().str.lower().isin(["nifty 50", "s&p cnx nifty", "cnx nifty"])]
        print(d, len(df), list(df.columns))
        print("   ", row.to_dict("records"))
    except Exception as e:
        print(d, "PARSE", type(e).__name__, e, r.content[:200])
# count coverage: how many trading days of 2015 have a file with a numeric P/E
ok = miss = 0
for x in pd.bdate_range("2015-01-01", "2015-03-31"):
    r = n.get(f"{ARCHIVES}/content/indices/ind_close_all_{x:%d%m%Y}.csv", tries=1)
    if r is None: miss += 1; continue
    df = pd.read_csv(io.BytesIO(r.content)); df.columns = [c.strip() for c in df.columns]
    row = df[df["Index Name"].astype(str).str.strip().str.lower().isin(["nifty 50", "cnx nifty"])]
    pe = pd.to_numeric(row.get("P/E", pd.Series(dtype=float)), errors="coerce")
    ok += int(len(pe) > 0 and pe.notna().all())
print("Q1 2015 weekdays with numeric P/E:", ok, "missing files:", miss)
