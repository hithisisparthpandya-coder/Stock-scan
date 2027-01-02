"""Daily scan entry point.

  python scanner/run.py            # real run (used by GitHub Actions)
  python scanner/run.py --demo     # synthetic data, writes demo picks.json, no network
  FORCE=1 python scanner/run.py    # scan latest available day even if today has no file yet
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from funnel import apply_quality, market_filter, run_funnel  # noqa: E402
from notify import build_message, send_telegram  # noqa: E402
from strategy import build_panel, features, regime_info, signals  # noqa: E402

CACHE = ROOT / "data_cache"
HIST = CACHE / "history.csv.gz"
NIFTY = CACHE / "nifty.csv"
OUT = ROOT / "docs" / "data" / "picks.json"
IST = ZoneInfo("Asia/Kolkata")


def load_cfg() -> dict:
    cfg = json.loads((ROOT / "scanner" / "config.json").read_text())
    if os.environ.get("APP_URL"):
        cfg["app_url"] = os.environ["APP_URL"]
    return cfg


def write_result(result: dict):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    import jsonsafe
    jsonsafe.write(OUT, result, indent=1)
    print(f"Wrote {OUT}")


SERIES_SESSIONS = 60        # days of the other-series record kept (the data audit reads the last 20)
SERIES_BACKFILL = 20        # sessions filled once when the record is new (the stock-close audit's window)


def _series_path() -> Path:
    return CACHE / "series.csv.gz"


def _series_rows(df: pd.DataFrame, d) -> list[dict]:
    other = (df.attrs or {}).get("other_series") or {}
    day = pd.Timestamp(d).strftime("%Y-%m-%d")
    return [{"date": day, "symbol": k, "series": v} for k, v in sorted(other.items())]


def load_other_series() -> pd.DataFrame:
    """Who traded outside the EQ series each day (date, symbol, series), from NSE's own daily file. The price store
    keeps EQ only; the data audit uses this to tell a stock that moved to BE/BZ from a day the store lost."""
    p = _series_path()
    if not p.exists():
        return pd.DataFrame(columns=["date", "symbol", "series"])
    return pd.read_csv(p, dtype={"symbol": str, "series": str})


def update_other_series(nse, rows: list[dict], keep_days) -> pd.DataFrame:
    """Add today's other-series rows, backfill the audit's window once when the record is new, keep 60 sessions."""
    have = load_other_series()
    fresh = not _series_path().exists()
    rows = list(rows)
    if fresh:
        got = {r["date"] for r in rows}
        for x in keep_days[-SERIES_BACKFILL:]:
            day = pd.Timestamp(x)
            if day.strftime("%Y-%m-%d") in got:
                continue
            try:
                df = nse.bhavcopy(day.date())
            except Exception:               # noqa: BLE001 – a day that can't be read stays unknown (audit flags it)
                df = None
            if df is not None:
                rows += _series_rows(df, day)
    out = pd.concat([have, pd.DataFrame(rows, columns=["date", "symbol", "series"])], ignore_index=True)
    if len(out):
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        out = out.drop_duplicates(["date", "symbol"], keep="last")
        last = {pd.Timestamp(x).strftime("%Y-%m-%d") for x in keep_days[-SERIES_SESSIONS:]}
        out = out[out["date"].isin(last)].sort_values(["date", "symbol"])
    out.to_csv(_series_path(), index=False, compression="gzip")
    return out


def update_history(nse, cfg, today: dt.date) -> tuple[pd.DataFrame, pd.Series]:
    CACHE.mkdir(exist_ok=True)
    hist = pd.read_csv(HIST, parse_dates=["date"]) if HIST.exists() else pd.DataFrame()
    if len(hist) and "open" not in hist.columns:      # cache from v1.0/1.1 lacks open/prev close: rebuild
        print("Old cache format: rebuilding history with open and previous-close prices")
        hist = pd.DataFrame()
    if len(hist):
        start = hist["date"].max().date() + dt.timedelta(days=1)
    else:
        hist = pd.DataFrame()
        start = today - dt.timedelta(days=cfg["backfill_calendar_days"])
        print(f"No cache found: backfilling from {start} (one-time, ~5-10 min)")
    nifty = pd.read_csv(NIFTY, parse_dates=["date"]).set_index("date")["close"] if NIFTY.exists() \
        else pd.Series(dtype=float)

    new_frames, new_nifty, series_rows = [], {}, []
    # a download that failed on an earlier run leaves a hole; re-try weekdays of the last 2 weeks we don't have
    if len(hist):
        have_days = set(pd.to_datetime(hist["date"]).dt.date)
        for back in range(14, 0, -1):
            g = start - dt.timedelta(days=back)
            if g.weekday() < 5 and g not in have_days:
                df = nse.bhavcopy(g)
                if df is not None and len(df):
                    print(f"  filled missing day {g}: {len(df)} stocks")
                    new_frames.append(df)
                    series_rows += _series_rows(df, g)
                    nc = nse.nifty_close(g)
                    if nc:
                        new_nifty[pd.Timestamp(g)] = nc
    d = start
    while d <= today:
        if d.weekday() < 5:
            df = nse.bhavcopy(d)
            if df is not None and len(df):
                new_frames.append(df)
                series_rows += _series_rows(df, d)
                nc = nse.nifty_close(d)
                if nc:
                    new_nifty[pd.Timestamp(d)] = nc
                print(f"  {d}: {len(df)} stocks")
        d += dt.timedelta(days=1)

    if new_frames:
        hist = pd.concat([hist, *new_frames], ignore_index=True)
        hist.attrs = {}                     # the per-day other-series record lives in its own file
    if new_nifty:
        nifty = pd.concat([nifty, pd.Series(new_nifty)])
    if hist.empty:
        raise SystemExit("No price data could be downloaded from NSE.")

    hist = hist.drop_duplicates(["date", "symbol"], keep="last")
    from nse import drop_stale_days
    hist, stale = drop_stale_days(hist)
    if stale:
        print(f"Dropped phantom sessions (repeat of the previous day's file, e.g. an NSE holiday): {stale}")
        nifty = nifty[~nifty.index.normalize().isin(pd.to_datetime(stale))]
    keep = sorted(hist["date"].unique())[-cfg["history_trading_days"]:]
    hist = hist[hist["date"].isin(keep)]
    hist.to_csv(HIST, index=False, compression="gzip")
    try:                                    # side record for the data audit; never blocks the scan
        update_other_series(nse, series_rows, keep)      # phantom (stale) days fall outside keep, so drop out
    except Exception as e:                  # noqa: BLE001
        print("Other-series record not updated:", type(e).__name__, e)
    # NSE publishes the index file after the stock file, so an early scan can store a day without its Nifty close;
    # re-ask for the last 60 sessions' holes, otherwise the 50/200-day averages stay off until the day ages out
    for g in [pd.Timestamp(x) for x in keep[-60:] if pd.Timestamp(x) not in nifty.index]:
        nc = nse.nifty_close(g.date())
        if nc:
            nifty[g] = nc
            print(f"  filled missing Nifty close {g.date()}: {nc}")
        else:
            print(f"  WARNING: no Nifty close for {g.date()} yet; using the previous one until NSE publishes it")
    nifty = nifty[~nifty.index.duplicated(keep="last")].sort_index()
    nifty.rename("close").rename_axis("date").to_csv(NIFTY)
    return hist, nifty


def to_pick(c: dict, cfg: dict, risk: float, names: dict) -> dict:
    """Strategy candidate → pick card, sized on the configured capital and the regime's risk."""
    import math
    entry, stop = c["close"], c["stop"]
    r = entry - stop
    qty = int(min(math.floor(cfg["capital"] * risk / r), math.floor(cfg["capital"] * cfg["max_position_pct"] / entry))) \
        if r > 0 and risk > 0 else 0
    return {"symbol": c["symbol"], "name": names.get(c["symbol"], ""), "setup": c["setup"],
            "low_priced": c["low_priced"], "entry": round(entry, 2), "stop": round(stop, 2),
            "target": round(entry + cfg["reward_risk"] * r, 2), "qty": qty, "capital": round(qty * entry, 0),
            "max_loss": round(qty * r, 0), "risk_pct": round(c["risk_pct"] * 100, 2),
            "vol_ratio": round(c["vol_ratio"], 2),
            "ret63_pct": round(c["ret63"] * 100, 1) if c["ret63"] is not None else None,
            "mom_pct": round(c["mom_pct"] * 100) if c["mom_pct"] is not None else None,
            "sma50": round(c["sma50"], 2), "sma200": round(c["sma200"], 2),
            "turnover_cr": round(c["turnover_cr"], 1), "score": round(c["score"] * 100, 1)}


def orderblock_outputs(P, feat, cfg, picks, led, names, results, excluded, bands, data_dir: Path, now,
                       hist=None, demo: bool = False) -> dict:
    """Writes orderblock.json (daily boards + first retests, test only) and charts.json (zone charts), adds
    the board universe (average range + zones) to universe.json for the intraday board, and paper-trades
    the first retests in ledger_orderblock.json (approved 2026-12-08; never the live picks)."""
    import math
    import orderblock as obm
    ob = obm.compute(P, feat, cfg)
    i = len(P["C"]) - 1
    as_of = P["C"].index[-1].date()
    # board universe: the 200 most-traded stocks (OrderBlock uses ~200 F&O stocks)
    tight = {s for s, b in bands.items() if b in set(cfg.get("exclude_bands", [2, 5]))}
    turn = feat["avgturn20"].iloc[i]
    ok = (P["C"].iloc[i] >= cfg["min_price"]) & turn.notna() & ~turn.index.isin(list(set(excluded) | tight))
    uni = list(turn[ok].nlargest(200).index)
    uj = data_dir / "universe.json"
    try:
        universe = json.loads(uj.read_text())
    except Exception:
        universe = {"stocks": {}}
    ind = {s: (v or {}).get("industry", "") for s, v in universe.get("stocks", {}).items()}
    soon = {s for s, d in results.items() if 0 <= (d - as_of).days <= cfg["results_window_days"]} if results else set()
    adr_prev = (P["H"] - P["L"]).iloc[-51:-1].mean()         # today's board: range of the 50 sessions before today
    adr_next = obm.avg_daily_range(P)                          # tomorrow's intraday board
    o, h, l, c = P["O"].iloc[i], P["H"].iloc[i], P["L"].iloc[i], P["C"].iloc[i]
    pc = P["C"].iloc[i - 1]
    st = obm.strength(o[uni].values, h[uni].values, l[uni].values, c[uni].values, adr_prev[uni].values)
    num = lambda x: None if x is None or pd.isna(x) else round(float(x), 2)
    rows = [{"symbol": s, "name": names.get(s, ""), "industry": ind.get(s, ""), "last": num(c[s]),
             "pchange": num((c[s] / pc[s] - 1) * 100) if pc[s] > 0 else None, "strength": float(st[k]),
             "zones": ob["zones"].get(s), "event": "results soon" if s in soon else None}
            for k, s in enumerate(uni)]
    boards = obm.board(rows)
    # first retests today (the research-d rules), sized like a pick
    f2 = {**feat, **{k: v for k, v in ob.items() if k != "zones"}}
    raw, counts, risk = signals(f2, P, i, cfg, "orderblock", set(excluded) | tight)
    retests = []
    for x in raw[:15]:
        r = x["close"] - x["stop"]
        qty = int(min(math.floor(cfg["capital"] * risk / r), math.floor(cfg["capital"] * cfg["max_position_pct"] / x["close"]))) if r > 0 else 0
        retests.append({"symbol": x["symbol"], "name": names.get(x["symbol"], ""), "entry": num(x["close"]),
                        "stop": num(x["stop"]), "r1": num(x.get("target")), "qty": qty, "max_loss": round(qty * r),
                        "rr": None if not x.get("target") else round((x["target"] - x["close"]) / r, 1),
                        "risk_pct": round(x["risk_pct"] * 100, 2), "event": "results soon" if x["symbol"] in soon else None,
                        "zone": (ob["zones"].get(x["symbol"]) or {}).get("bull")})
    # charts: board universe + anything the app shows
    show = set(uni) | {p["symbol"] for p in picks} | {p["symbol"] for p in led.get("open_positions", [])} | \
        {r["symbol"] for r in retests}
    charts = obm.chart_pack(P, feat, sorted(show), bars=60)
    charts["zones"] = {s: ob["zones"][s] for s in charts["stocks"] if s in ob["zones"]}
    charts["names"] = {s: names.get(s, "") for s in charts["stocks"]}
    charts["as_of"] = as_of.isoformat()
    import jsonsafe
    jsonsafe.write(data_dir / "charts.json", charts, separators=(",", ":"))
    universe["board"] = {s: {"adr": num(adr_next[s]), "zones": ob["zones"].get(s)} for s in uni}
    jsonsafe.write(uj, universe)
    doc = {"as_of": as_of.isoformat(), "generated_at": now.isoformat(timespec="minutes"),
           "universe": len(uni), "zones_found": sum(1 for s in uni if (ob["zones"].get(s) or {})),
           "boards": boards, "retests": retests, "retest_funnel": [{"stage": k, "count": v} for k, v in counts],
           "rules": obm.__doc__.split("\n\n", 1)[1].strip(), "status": "test only – not used for live picks"}
    jsonsafe.write(data_dir / "orderblock.json", doc, indent=1)
    print(f"Order blocks: {doc['zones_found']} of {len(uni)} board stocks have a zone; {len(retests)} first retests today")
    paper = None
    if hist is not None:   # paper test: same rules as the backtest, minus stocks with results due (their event-risk rule)
        from ledger import summary_line, update as update_ledger
        tradable = [{"symbol": r["symbol"], "stop": r["stop"], "entry": r["entry"], "setup": "Order block retest"}
                    for r in retests if not r["event"] and r["qty"] >= 1]
        oled = update_ledger(data_dir / "ledger_orderblock.json", hist, feat, tradable, cfg, "orderblock", demo=demo)
        paper = {"summary": summary_line(oled).replace("Paper account", "Order-block paper account"),
                 "queued": oled["queued"], "events": oled["events_latest"][-10:]}
        doc["paper"] = paper
        jsonsafe.write(data_dir / "orderblock.json", doc, indent=1)
    return {"paper": paper,"retests": [r["symbol"] for r in retests], "bullish_top": [r["symbol"] for r in boards["bullish"][:5]],
            "bearish_top": [r["symbol"] for r in boards["bearish"][:5]]}


def expected_session(now: dt.datetime, publish_hour: int = 18) -> dt.date:
    """Latest weekday whose NSE bhavcopy should be out by `now` (IST). Before 6 pm the day's file
    isn't expected yet, so a run that GitHub's scheduler starts late (e.g. 4 am the next day) still
    scans the previous session instead of waiting for a file that can't exist yet."""
    d = now.date() if now.hour >= publish_hour else now.date() - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def missing_file_alert(now: dt.datetime, want: dt.date, latest: dt.date, mark: Path, holidays: set) -> str | None:
    """Telegram text when the session's NSE file is 3+ hours overdue (after 9 pm IST) and that day wasn't an NSE
    holiday – once per date. A download failure used to look exactly like a holiday and passed in silence."""
    if want in holidays or now.astimezone(IST) < dt.datetime.combine(want, dt.time(21, 0), IST):
        return None
    done = set(mark.read_text().split()) if mark.exists() else set()
    if want.isoformat() in done:
        return None
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.write_text("\n".join(sorted(done | {want.isoformat()})[-30:]))
    return (f"⚠️ <b>Scan missing for {want.isoformat()}</b>: NSE's price file couldn't be downloaded "
            f"(latest on file: {latest.isoformat()}). No picks or paper-ledger update until it arrives; "
            "the next scheduled run will retry.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-telegram", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    now = dt.datetime.now(IST)

    if args.demo:
        from demo import make_history, make_quality
        hist, nifty, excluded, names = make_history()
        bands, results, funds_demo = make_quality(now.date())
        surv_ok, circulars = True, [
            {"source": "SEBI", "title": "Demo circular – real ones appear here after the first live scan",
             "link": "https://www.sebi.gov.in/", "date": now.date().isoformat()}]
    else:
        from nse import NSE
        nse = NSE()
        hist, nifty = update_history(nse, cfg, now.date())
        from corp_actions import with_listed_actions
        hist = with_listed_actions(nse, hist, OUT.parent / "corporate_actions.json", now.date())
        excluded, surv_ok = nse.surveillance_symbols()
        names = nse.company_names()
        circulars = nse.circulars()
        bands = nse.price_bands()
        results = nse.upcoming_results()
        try:                                    # research data for post-results drift; never blocks the scan
            from results_history import record
            record(OUT.parent / "results_history.json", results, now.date())
        except Exception as e:                  # noqa: BLE001
            print("Results history not updated:", type(e).__name__, e)
        from nse import is_fund
        funds_listed = nse.etf_symbols()
        excluded = set(excluded) | funds_listed | {s for s in hist["symbol"].unique() if is_fund(s)}

    latest = hist["date"].max().date()
    want = expected_session(now)
    if not args.demo and latest < want and not os.environ.get("FORCE"):
        print(f"No NSE file for {want} yet (latest {latest}). Holiday, not yet published, or the download failed.")
        msg = missing_file_alert(now, want, latest, CACHE / "missing_alerts.txt", nse.trading_holidays())
        if msg:
            print("Overdue and not an NSE holiday: alerting.")
            if not args.no_telegram:
                send_telegram(msg)
        return
    if not args.demo and OUT.exists() and not os.environ.get("FORCE"):
        prev = json.loads(OUT.read_text())
        if prev.get("as_of") == latest.isoformat() and not prev.get("demo"):
            print(f"Already scanned {latest}; nothing to do (backup run).")
            return

    audit = None
    if not args.demo:
        try:                                    # data audit: cross-check vs a second source; never blocks the scan
            import data_audit
            days = sorted(pd.to_datetime(hist["date"].unique()))
            ca_from = days[-data_audit.SESSIONS - 1].date() if len(days) > data_audit.SESSIONS else days[0].date()
            audit = data_audit.run(OUT.parent / "data_audit.json", nifty, hist["date"].unique(),
                                   nse.holiday_names(), now.date(), hist=hist,
                                   actions=nse.corporate_actions(ca_from, days[-1].date()),
                                   series=load_other_series())
        except Exception as e:                  # noqa: BLE001
            print("Data audit failed:", type(e).__name__, e)

    P = build_panel(hist)
    feat = features(P, nifty, cfg)
    strategy = cfg.get("live_strategy", "baseline")
    if strategy == "adaptive":
        tight = {s for s, b in bands.items() if b in set(cfg.get("exclude_bands", [2, 5]))}
        raw, counts, risk = signals(feat, P, len(P["C"]) - 1, cfg, "adaptive", set(excluded) | tight)
        tech = {"as_of": P["C"].index[-1].date().isoformat(),
                "funnel": [{"stage": k, "count": v} for k, v in counts],
                "candidates": [to_pick(c, cfg, risk, names) for c in raw]}
        tech["candidates"] = [c for c in tech["candidates"] if c["qty"] >= 1]
    else:
        tech = run_funnel(hist, cfg, excluded, names, bands)
    cands = tech["candidates"][: cfg["fundamentals_max"]]
    if args.demo:
        funds = funds_demo
    else:
        from fundamentals import fetch
        print(f"Fetching fundamentals for {len(cands)} candidates")
        funds = fetch([c["symbol"] for c in cands], CACHE / "fundamentals.json")
    picks, qcounts = apply_quality(cands, funds, results, now.date(), cfg)
    covered = sum(1 for c in cands if funds.get(c["symbol"]))
    result = {"as_of": tech["as_of"], "funnel": tech["funnel"] + [{"stage": k, "count": v} for k, v in qcounts],
              "picks": picks}
    result["market"] = market_filter(nifty)
    result["regime"] = regime_info(feat)
    result["strategy"] = strategy
    result["surveillance_checked"] = bool(surv_ok)
    if audit:
        result["data_audit"] = {"status": audit["status"], "mismatches": audit["mismatch_count"]}
    result["circulars"] = circulars
    from ledger import summary_line, update as update_ledger
    led = update_ledger(OUT.parent / "ledger.json", hist, feat, picks, cfg, strategy, demo=args.demo)
    result["paper"] = {"summary": summary_line(led), "events": led["events_latest"][-10:],
                       "queued": led["queued"]}
    try:   # did past picks become top performers?
        from scorecard import summary_line as sc_line, update as update_scorecard
        sc = update_scorecard(OUT.parent / "scorecard.json", P, feat, cfg, tech["as_of"], picks, demo=args.demo)
        result["scorecard"] = {"summary": sc["summary"], "line": sc_line(sc)}
    except Exception as e:
        import traceback
        traceback.print_exc()
        result.setdefault("warnings_internal", []).append(f"Scorecard failed: {type(e).__name__}")
    try:   # sentiment layer: universe for the live job, Market Mood, sentiment-adjusted list + its paper ledger
        from market_intel import evening_intel
        universe, sent = evening_intel(None if args.demo else nse, P, feat, picks, names, bands, results, cfg, now,
                                       demo=args.demo)
        import jsonsafe
        jsonsafe.write(OUT.parent / "universe.json", universe)
        chosen = [x for x in sent["list"] if x["status"] == "suggested"]
        sled = update_ledger(OUT.parent / "ledger_sentiment.json", hist, feat, chosen, cfg, strategy,
                             demo=args.demo, risk_mult=sent["mood"]["risk_mult"])
        sent["paper"] = {"summary": summary_line(sled).replace("Paper account", "Sentiment paper account"),
                         "queued": sled["queued"]}
        result["sentiment"] = sent
    except Exception as e:  # never lose the main scan over the optional layer
        import traceback
        traceback.print_exc()
        result.setdefault("warnings_internal", []).append(f"Sentiment layer failed: {type(e).__name__}")
    try:   # research (b) paper test: adaptive funnel, breakouts only – its own ledger, never the live picks
        bcfg = dict(cfg, breakout_only=True)
        tight = {s for s, b in bands.items() if b in set(cfg.get("exclude_bands", [2, 5]))}
        raw, _, brisk = signals(feat, P, len(P["C"]) - 1, bcfg, "adaptive", set(excluded) | tight)
        bc = [c for c in (to_pick(c, cfg, brisk, names) for c in raw) if c["qty"] >= 1][: cfg["fundamentals_max"]]
        if args.demo:
            bfunds = funds_demo
        else:
            from fundamentals import fetch
            bfunds = fetch([c["symbol"] for c in bc], CACHE / "fundamentals.json") if bc else {}
        bpicks, _ = apply_quality(bc, bfunds, results, now.date(), cfg)
        bled = update_ledger(OUT.parent / "ledger_breakout.json", hist, feat, bpicks, cfg, "adaptive", demo=args.demo)
        result["breakout_paper"] = {"summary": summary_line(bled).replace("Paper account", "Breakout paper account"),
                                    "picks": [p["symbol"] for p in bpicks], "queued": bled["queued"]}
    except Exception as e:  # optional test ledger – never lose the main scan over it
        import traceback
        traceback.print_exc()
        result.setdefault("warnings_internal", []).append(f"Breakout paper ledger failed: {type(e).__name__}")
    try:   # research (d): order-block zones, strength boards and zone charts for the app – never the live picks
        result["orderblock"] = orderblock_outputs(P, feat, cfg, picks, led, names, results, excluded, bands,
                                                  OUT.parent, now, hist=hist, demo=args.demo)
    except Exception as e:  # optional layer – never lose the main scan over it
        import traceback
        traceback.print_exc()
        result.setdefault("warnings_internal", []).append(f"Order-block layer failed: {type(e).__name__}")
    try:   # walk-forward selector paper ledger (asset prices in INR) – never the live picks
        from global_assets import fetch as fetch_assets
        from selector_ledger import rule_signals, update as update_selector
        lib_path = OUT.parent / "library.json"
        lib = json.loads(lib_path.read_text()) if lib_path.exists() else None
        assets = None if args.demo else fetch_assets(start=f"{now.year - 4}-01-01", cache=CACHE / "global.csv")
        if assets is not None and lib and "pe_bands" in json.dumps(lib.get("selector", {})):
            try:   # the valuation-timing strategy needs NSE's recent month-end Nifty P/E
                from valuation import nifty_pe_history, with_pe
                start = (pd.Timestamp(now.date()) - pd.DateOffset(months=4)).strftime("%Y-%m")
                assets = with_pe(assets, nifty_pe_history(nse, CACHE / "nifty_pe.csv", start=start,
                                                          today=pd.Timestamp(now.date())))
            except Exception as e:
                print("Nifty P/E unavailable:", type(e).__name__, e)
        sel = update_selector(OUT.parent / "ledger_selector.json", lib, assets, cfg["capital"], demo=args.demo,
                              stocks=P["C"],          # split-adjusted closes for the stock strategies
                              rule_source=lambda ids: rule_signals(P, feat, cfg, ids))
        result["selector_paper"] = {k: sel[k] for k in ("changed", "equity", "return_pct", "last_date")}
        print(f"Selector paper ledger: ₹{sel['equity']:,.0f}, marked to {sel['last_date']}, "
              f"{len(sel['slots'])} slots, pending {(sel['pending'] or {}).get('month')}")
    except Exception as e:  # optional test ledger – never lose the main scan over it
        import traceback
        traceback.print_exc()
        result.setdefault("warnings_internal", []).append(f"Selector paper ledger failed: {type(e).__name__}")
    result["generated_at"] = now.isoformat(timespec="minutes")
    result["config"] = {k: cfg[k] for k in ("capital", "risk_pct", "max_position_pct", "reward_risk",
                                            "min_turnover_cr", "vol_mult", "max_stop_pct", "min_roe",
                                            "max_de", "min_mcap_cr", "results_window_days")}
    result["demo"] = bool(args.demo)
    warnings = []
    if not surv_ok:
        warnings.append("NSE ASM/GSM lists could not be fetched today – check each pick on nseindia.com.")
    if not bands:
        warnings.append("NSE price-band list unavailable today – check that a pick isn't in a 2% or 5% band.")
    if not results:
        warnings.append("NSE results calendar unavailable today – results dates come from Yahoo where available; "
                        "confirm on nseindia.com before buying.")
    if cands and covered < len(cands):
        warnings.append(f"Fundamentals found for {covered} of {len(cands)} candidates; "
                        "picks marked ⚠ need a manual check on screener.in.")
    if warnings:
        result["warnings"] = warnings
    result["checks"] = {"surveillance": bool(surv_ok), "price_bands": bool(bands),
                        "results_calendar": bool(results), "fundamentals_covered": covered,
                        "fundamentals_checked": len(cands)}
    write_result(result)

    if not args.no_telegram:
        send_telegram(build_message(result, cfg))


if __name__ == "__main__":
    main()
