"""Tests for the sentiment engine, movers analysis and the live job (demo mode, no network).
Run: python scanner/test_sentiment.py"""
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import sentiment as S  # noqa: E402
from market_intel import (IST, explain_move, parse_all_indices, parse_fii_dii, parse_index_quotes,  # noqa: E402
                          parse_market_status)

UTC = dt.timezone.utc
NOW = dt.datetime(2026, 11, 16, 6, 0, tzinfo=UTC)


def test_headline_signs():
    pos = ["Tata Motors profit jumps 40%, beats estimates", "L&T bags order worth Rs 5,000 crore",
           "Brokerage upgrades Infosys to buy, raises target", "Sun Pharma gets USFDA approval for drug"]
    neg = ["HDFC Bank shares fall after downgrade", "Paytm loss widens; shares slump",
           "SEBI order bars promoters of XYZ", "Company defaults on bond payment"]
    for h in pos:
        assert S.score_headline(h) > 0.3, h
    for h in neg:
        assert S.score_headline(h) < -0.3, h
    assert S.score_headline("Nifty ends flat in a quiet session") == 0
    for h in pos + neg:
        assert -1 <= S.score_headline(h) <= 1


def test_negation_and_denial():
    assert S.score_headline("Company does not see margin pressure") > 0
    assert S.score_headline("Firm fails to win order") < 0
    assert -1 < S.score_headline("Company denies fraud allegations") < 0     # denial is still not good news
    assert S.red_flag("Auditor resigns at XYZ") and S.red_flag("ED raids promoter premises")
    assert not S.red_flag("Company denies fraud allegations")


def test_specific_phrase_wins_over_generic():
    # "profit jumps" (+2) must be matched before the generic "jumps" (+1.2)
    assert S.score_headline("Profit jumps") > S.score_headline("Shares jump")


def test_stock_sentiment_decay_and_matching():
    keys = S.name_keys("TATAMOTORS", "Tata Motors Limited")
    fresh = [{"title": "Tata Motors bags order", "published": NOW - dt.timedelta(hours=1)}]
    old = [{"title": "Tata Motors bags order", "published": NOW - dt.timedelta(hours=48)}]
    other = [{"title": "Maruti bags order", "published": NOW}]
    a, b = S.stock_sentiment(fresh, keys, NOW), S.stock_sentiment(old, keys, NOW)
    assert a["N"] > b["N"] > 0
    assert S.stock_sentiment(other, keys, NOW)["count"] == 0
    assert S.stock_sentiment([{"title": "Tata Motors bags order", "published": NOW - dt.timedelta(days=5)}], keys, NOW)["count"] == 0
    assert "itc" in S.name_keys("ITC", "ITC Limited")
    rp = S.name_keys("RPOWER", "Reliance Power Limited")
    assert not S.mentions("Reliance Industries shares rebound 15%", rp) and S.mentions("Reliance Power hits upper circuit", rp)
    assert S.mentions("Larsen & Toubro bags order", S.name_keys("LT", "Larsen & Toubro Limited"))


def test_market_mood_bounds_and_bands():
    lo = S.market_mood(breadth=0.1, advances=50, declines=450, vix=30, nifty=90, nifty_sma50=100, news_avg=-0.8, flows_cr=-8000)
    hi = S.market_mood(breadth=0.9, advances=450, declines=50, vix=10, nifty=110, nifty_sma50=100, news_avg=0.8, flows_cr=8000)
    assert 0 <= lo["score"] < 35 and lo["band"] == "fear" and lo["risk_mult"] == 0 and lo["max_new"] == 0
    assert 65 <= hi["score"] <= 100 and hi["risk_mult"] == 1.0
    part = S.market_mood(breadth=0.5)
    assert part["score"] == 50 and len(part["components"]) == 1
    assert S.market_mood()["score"] is None
    for m in (lo, hi, part):
        assert m["risk_mult"] <= 1.0          # mood can never raise risk


def test_adjusted_list_veto_and_limits():
    picks = [{"symbol": "AAA", "score": 80, "entry": 100, "stop": 95}, {"symbol": "BBB", "score": 70, "entry": 50, "stop": 48},
             {"symbol": "CCC", "score": 60, "entry": 20, "stop": 19}, {"symbol": "DDD", "score": 90, "entry": 10, "stop": 9.5}]
    news = {"CCC": {"N": 0.8, "headlines": [], "red_flag": False, "count": 2},
            "DDD": {"N": -0.2, "headlines": [], "red_flag": True, "count": 1}}
    cautious = S.market_mood(breadth=0.42)
    out = S.adjusted_list(picks, news, {}, cautious)
    st = {x["symbol"]: x["status"] for x in out}
    assert st["DDD"] == "vetoed"
    assert sum(1 for x in out if x["status"] == "suggested") == 2         # cautious → max 2
    assert out[0]["symbol"] == "AAA" and out[1]["symbol"] == "CCC"         # 60 + 15·0.8 = 72 > 70
    fear = S.adjusted_list(picks, news, {}, S.market_mood(breadth=0.1))
    assert not any(x["status"] == "suggested" for x in fear)


def test_explain_move_reasons():
    q = {"pchange": 6.0, "open": 104, "prev_close": 100, "last": 106, "high": 106.2, "low": 103.5, "volume": 900_000,
         "year_high": 106.1, "year_low": 60}
    ctx = {"avgvol20": 200_000, "sma50": 95, "hh20": 104, "ll20": 90, "band": None}
    peer = {"industry": "Metals", "median": 2.4, "n": 8}
    news = S.stock_sentiment([{"title": "XYZ bags order worth Rs 900 crore", "published": NOW}], [], NOW, already_matched=True)
    r = explain_move("XYZ", q, ctx, peer, news, [], None, 0.5, dt.date(2026, 11, 16))
    assert r["verdict"].startswith("Likely news")
    txt = " ".join(r["reasons"])
    assert "Heavy volume" in txt and "Sector-wide" in txt
    quiet = explain_move("XYZ", {"pchange": -4, "last": 96, "prev_close": 100}, {}, None, None, [], None, 1.0, dt.date(2026, 11, 16))
    assert quiet["verdict"] == "No clear driver found"


def test_nse_parsers():
    data = {"advance": {"advances": "300", "declines": "190", "unchanged": "10"},
            "data": [{"symbol": "NIFTY 500", "priority": 1, "lastPrice": 23000},
                     {"symbol": "ABC", "priority": 0, "open": 10, "dayHigh": 11, "dayLow": 9.5, "lastPrice": "1,050.5",
                      "previousClose": 10, "pChange": 5, "totalTradedVolume": 1000, "totalTradedValue": 5e7,
                      "meta": {"companyName": "Abc Ltd", "industry": "Metals"}},
                     {"symbol": "DEF", "priority": 0, "lastPrice": 20, "previousClose": 21, "pChange": -4.76,
                      "meta": {"companyName": "Def Ltd", "industry": "IT"}}]}
    q, ad = parse_index_quotes(data)
    assert q.loc["ABC", "last"] == 1050.5 and q.loc["ABC", "industry"] == "Metals" and abs(q.loc["ABC", "value_cr"] - 5) < 1e-9
    assert ad["advances"] == 300 and "NIFTY 500" not in q.index
    assert parse_all_indices({"data": [{"index": "INDIA VIX", "last": 13.2, "percentChange": -1.1}]})["INDIA VIX"]["last"] == 13.2
    assert parse_market_status({"marketState": [{"market": "Capital Market", "marketStatus": "Open"}]})["status"] == "Open"
    f = parse_fii_dii([{"category": "FII/FPI *", "netValue": "-1234.5", "date": "13-Nov-2026"},
                       {"category": "DII **", "netValue": "2000", "date": "13-Nov-2026"}])
    assert f["fii"] == -1234.5 and f["dii"] == 2000


def _new_shape(n):
    """NSE's marketWatchApi getIndicesData reply: rows under data.data, flat companyName, no industry."""
    rows = [{"symbol": "NIFTY 500", "priority": 1, "lastPrice": 23000, "pChange": 0.5}]
    rows += [{"symbol": f"S{i}", "priority": 0, "companyName": f"Stock {i} Ltd", "open": 100, "dayHigh": 103,
              "dayLow": 99, "lastPrice": 102 if i % 4 else 98, "previousClose": 100, "pChange": 2.0 if i % 4 else -2.0,
              "totalTradedVolume": 1000, "totalTradedValue": 5e7, "yearHigh": 120, "yearLow": 80,
              "perChange30d": 1.5} for i in range(n)]
    return {"data": {"data": rows}}


def test_new_nse_snapshot_shape_is_parsed():
    q, ad = parse_index_quotes(_new_shape(8))
    assert len(q) == 8 and "NIFTY 500" not in q.index
    assert q.at["S1", "name"] == "Stock 1 Ltd" and q.at["S1", "industry"] == ""
    assert q.at["S1", "last"] == 102 and q.at["S1", "value_cr"] == 5
    assert ad == {"advances": 6, "declines": 2, "unchanged": 0}      # counted from the rows


def test_nifty500_snapshot_rejects_a_partial_or_wrong_index_reply():
    import market_intel as mi
    real = mi.nse_json
    try:
        mi.nse_json = lambda nse, path, referer=None: _new_shape(50)
        q, _ = mi.nifty500_snapshot(None)
        assert not len(q)                      # 50 rows is not the Nifty 500: caller falls back to Yahoo
        # NSE answers symbol=500 with a 50-stock index; only the full index name returns all 500 (checked 2026-12-08)
        mi.nse_json = lambda nse, path, referer=None: _new_shape(500 if path.endswith("symbol=NIFTY%20500") else 50)
        q, _ = mi.nifty500_snapshot(None)
        assert len(q) == 500
        mi.nse_json = lambda nse, path, referer=None: None
        assert not len(mi.nifty500_snapshot(None)[0])
    finally:
        mi.nse_json = real


def test_watched_stocks_outside_the_snapshot_are_filled():
    from market_intel import fill_missing
    q, _ = parse_index_quotes(_new_shape(3))
    asked = []

    def fetch(syms):
        asked.extend(syms)
        return parse_index_quotes({"data": {"data": [{"symbol": "SMALLCO", "priority": 0, "lastPrice": 55,
                                                      "pChange": -3.0}]}})[0]
    out = fill_missing(q, {"S1", "SMALLCO"}, fetch)
    assert asked == ["SMALLCO"] and out.at["SMALLCO", "last"] == 55 and len(out) == 4
    assert len(fill_missing(q, {"S1", "GONE"}, lambda s: pd.DataFrame())) == 3


def test_yahoo_quotes_retries_symbols_that_failed():
    """Threaded Yahoo downloads can lose a few tickers ('database is locked'); they get one more try."""
    import types
    from market_intel import yahoo_quotes
    calls = []

    def download(tick, threads=True, **kw):
        calls.append((list(tick), threads))
        got = [t for t in tick if not (t == "B.NS" and len(calls) == 1)]
        bar = pd.DataFrame({"Open": [1.0, 1], "High": [2.0, 2], "Low": [1.0, 1], "Close": [1.0, 1.1], "Volume": [10, 10]})
        return pd.concat({t: bar for t in got}, axis=1)
    old = sys.modules.get("yfinance")
    sys.modules["yfinance"] = types.SimpleNamespace(download=download)
    try:
        q = yahoo_quotes(["A", "B"])
    finally:
        if old is None:
            del sys.modules["yfinance"]
        else:
            sys.modules["yfinance"] = old
    assert set(q.index) == {"A", "B"}
    assert calls[1] == (["B.NS"], False)


def test_sector_moves_come_from_official_closes():
    from market_intel import sector_moves
    ch = pd.Series({"TCS": 0.02, "INFY": 0.04, "WIPRO": 0.03, "SBIN": -0.01, "NOIND": 0.2})
    m = sector_moves(ch, {"TCS": "IT", "INFY": "IT", "WIPRO": "IT", "SBIN": "Banks", "ABSENT": "IT"})
    assert m == {"IT": 3.0, "Banks": -1.0}


def test_scorecard_ranks_the_best_stock_first():
    import json as _j
    from demo import make_long_history
    from strategy import build_panel, features
    import scorecard
    cfg = _j.loads((Path(__file__).parent / "config.json").read_text())
    hist, nifty = make_long_history(years=2, n_stocks=80)
    P = build_panel(hist); f = features(P, nifty, cfg)
    t = len(P["C"]) - 30
    d = P["C"].index[t].date().isoformat()
    r5 = (P["C"].iloc[t + 5] / P["O"].iloc[t + 1] - 1).where(f["avgturn20"].iloc[t] >= cfg["min_turnover_cr"]).dropna()
    best, worst = r5.idxmax(), r5.idxmin()
    ev = scorecard.evaluate(P, f, cfg, d, [best, worst])
    rows = {x["symbol"]: x for x in ev["5d"]["picks"]}
    assert rows[best]["rank"] == 1 and rows[best]["pctile"] == 100 and rows[worst]["pctile"] < 5
    s = scorecard.summarize([{"date": d, "symbols": [best, worst], "eval": ev}])
    assert s["5d"]["hit_pct"] == 50.0 and s["5d"]["in_top50"] >= 1


def test_live_and_evening_demo_end_to_end():
    """Runs the evening demo scan and the live job in a scratch copy of the repo; checks live.json."""
    root = Path(__file__).resolve().parents[1]
    tmp = Path(tempfile.mkdtemp())
    shutil.copytree(root / "scanner", tmp / "scanner", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp / "docs" / "data").mkdir(parents=True)
    for cmd in (["scanner/run.py", "--demo", "--no-telegram"], ["scanner/live.py", "--demo"]):
        p = subprocess.run([sys.executable, *cmd], cwd=tmp, capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stdout[-800:] + p.stderr[-1500:]
    picks = json.loads((tmp / "docs/data/picks.json").read_text())
    assert picks["sentiment"]["mood"]["score"] is not None
    assert (tmp / "docs/data/universe.json").exists() and (tmp / "docs/data/ledger_sentiment.json").exists()
    assert (tmp / "docs/data/scorecard.json").exists() and "scorecard" in picks
    live = json.loads((tmp / "docs/data/live.json").read_text())
    assert len(live["movers"]["gainers"]) == 10 and len(live["movers"]["losers"]) == 10
    assert all(g["reasons"] for g in live["movers"]["gainers"][:3])
    assert live["mood"]["score"] is not None and live["watch"]
    assert "NaN" not in (tmp / "docs/data/live.json").read_text()


def test_live_late_run_saves_one_closing_snapshot():
    from live import last_close, needs_closing_snapshot
    fri_late = dt.datetime(2026, 11, 27, 18, 30, tzinfo=IST)      # Friday after the close
    sat_4am = dt.datetime(2026, 11, 28, 4, 0, tzinfo=IST)
    mon_8am = dt.datetime(2026, 11, 30, 8, 0, tzinfo=IST)
    fri_noon = dt.datetime(2026, 11, 27, 12, 0, tzinfo=IST)
    assert last_close(fri_late) == dt.date(2026, 11, 27)
    assert last_close(sat_4am) == dt.date(2026, 11, 27)
    assert last_close(mon_8am) == dt.date(2026, 11, 27)
    assert last_close(fri_noon) == dt.date(2026, 11, 26)
    assert needs_closing_snapshot("2026-11-14T09:20+05:30", sat_4am)
    assert needs_closing_snapshot("", sat_4am)
    assert needs_closing_snapshot("2026-11-27T15:10+05:30", fri_late)
    assert not needs_closing_snapshot("2026-11-27T15:35+05:30", sat_4am)
    assert not needs_closing_snapshot("2026-11-28T04:00+05:30", mon_8am)



def test_live_holiday_date_and_escaped_alerts():
    import live
    assert live.trade_date("08-Dec-2026 15:30") == dt.date(2026, 12, 8) and live.trade_date("") is None
    w = [{"symbol": "M&M", "role": "pick", "flags": [], "pchange": 3.4, "last": 2900.0}]
    (k, txt), = live.alerts_for(w, set(), "2026-12-08")
    assert "M&amp;M" in txt and "M&M (" not in txt

# ---------------------------------------------------------------- keeper: the reliable clock for live + scan
def _ist(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=IST)


def test_keeper_slots_cover_the_session_and_the_evening_scan():
    from keeper import slots
    wed = slots(dt.date(2026, 12, 9))
    sess = [t.strftime("%H:%M") for t, wf in wed if wf == "live.yml#session"]
    assert sess[0] == "09:05" and sess[-1] == "15:35" and len(sess) == 14       # every 30 min: restarts a dead session
    assert [t.strftime("%H:%M") for t, wf in wed if wf == "live.yml"] == ["16:05"]        # closing snapshot
    assert [t.strftime("%H:%M") for t, wf in wed if wf == "scan.yml"] == ["19:35", "21:35"]
    assert slots(dt.date(2026, 12, 12)) == []                      # Saturday


def test_keeper_dispatches_each_slot_once_and_hands_off_before_its_time_limit():
    import keeper
    clock = [_ist("2026-12-09T08:50")]
    sent = []

    def sleep_until(t):
        assert t >= clock[0]
        clock[0] = t
    keeper.run(now=lambda: clock[0], sleep_until=sleep_until, dispatch=sent.append, budget=dt.timedelta(hours=5, minutes=40))
    live = [t for t, w in sent if w.startswith("live.yml")]
    assert sent[-1][1] == "keeper.yml"                             # successor started before the limit
    assert clock[0] - _ist("2026-12-09T08:50") <= dt.timedelta(hours=5, minutes=40)
    assert sent[0] == (_ist("2026-12-09T09:05"), "live.yml#session") and len(live) == len(set(live))
    # the successor starts 2 minutes later and continues without repeating or skipping a slot
    clock[0] += dt.timedelta(minutes=2)
    more = []
    keeper.run(now=lambda: clock[0], sleep_until=sleep_until, dispatch=more.append, budget=dt.timedelta(hours=5, minutes=40))
    times = [t for t, w in sent + more if w != "keeper.yml"]
    assert times == sorted(times) and len(times) == len(set(times))
    assert (_ist("2026-12-09T19:35"), "scan.yml") in more and (_ist("2026-12-09T16:05"), "live.yml") in sent + more


def test_keeper_sleeps_through_the_weekend_in_handoffs():
    import keeper
    clock = [_ist("2026-12-11T22:00")]                            # Friday night
    sent = []

    def sleep_until(t):
        clock[0] = t
    for _ in range(12):
        keeper.run(now=lambda: clock[0], sleep_until=sleep_until, dispatch=sent.append, budget=dt.timedelta(hours=5, minutes=40))
        clock[0] += dt.timedelta(minutes=1)
    work = [(t, w) for t, w in sent if w != "keeper.yml"]
    assert work[0] == (_ist("2026-12-14T09:05"), "live.yml#session")      # first job is Monday's open


def test_keeper_dispatch_posts_to_the_github_api():
    import keeper
    calls = []

    class R:
        status_code = 204
    keeper.dispatch_workflow("live.yml", token="t", repo="o/r", post=lambda url, **kw: calls.append((url, kw)) or R())
    url, kw = calls[0]
    assert url == "https://api.github.com/repos/o/r/actions/workflows/live.yml/dispatches"
    assert kw["json"] == {"ref": "main"} and kw["headers"]["Authorization"] == "Bearer t"
    keeper.dispatch_workflow("live.yml#session", token="t", repo="o/r", post=lambda url, **kw: calls.append((url, kw)) or R())
    assert calls[1][0].endswith("/live.yml/dispatches") and calls[1][1]["json"] == {"ref": "main", "inputs": {"session": "true"}}


def test_delayed_prices_are_labelled_in_alerts():
    from live import alert_header
    assert "delayed" not in alert_header({"prices": "NSE Nifty 500 snapshot"})
    assert "~15 min delayed" in alert_header({"prices": "Yahoo Finance (~15 min delayed)"})


# ---------------------------------------------------------------- cm-market connector (first live price source)
class _FakeMCP:
    """Speaks just enough MCP over HTTP: initialize → session id, then tools/call answered from `tools`."""
    def __init__(self, tools, sse=False):
        self.tools, self.sse, self.calls = tools, sse, []

    def __call__(self, url, headers=None, json=None, timeout=None):
        import json as js
        self.calls.append((json.get("method"), headers.get("Mcp-Session-Id"), json.get("params")))
        if json["method"] == "initialize":
            body = {"jsonrpc": "2.0", "id": json["id"], "result": {"protocolVersion": "2025-03-26", "capabilities": {}}}
        elif "id" not in json:
            return type("R", (), {"status_code": 202, "headers": {}, "text": ""})()
        else:
            name, args = json["params"]["name"], json["params"]["arguments"]
            body = {"jsonrpc": "2.0", "id": json["id"], "result": {"content": [{"type": "text", "text": js.dumps(self.tools[name](args))}]}}
        text = ("event: message\ndata: " + js.dumps(body) + "\n\n") if self.sse else js.dumps(body)
        return type("R", (), {"status_code": 200, "text": text,
                              "headers": {"Mcp-Session-Id": "abc", "Content-Type": "text/event-stream" if self.sse else "application/json"}})()


def _stock(sym, ltp, pc):
    return {"symbol": sym, "series": "EQ", "openPrice": pc, "highPrice": ltp + 1, "lowPrice": pc - 1, "preClosePrice": pc,
            "lastTradedPrice": ltp, "change": ltp - pc, "perChange": round((ltp / pc - 1) * 100, 2), "volume": 1000,
            "value": 12.5, "fiftyTwoWeekHigh": 200, "fiftyTwoWeekLow": 50, "perChange30d": 1.0, "latestTimestamp": "2026-12-09 11:00:00"}


def _cm_tools(updated="2026-12-09T05:30:00Z"):
    book = {"RELIANCE": _stock("RELIANCE", 1324.9, 1327.1), "RELAXO": _stock("RELAXO", 500, 490),
            "TCS": _stock("TCS", 3000, 2970), "360ONE": _stock("360ONE", 1100, 1100)}
    eq = lambda a: {"segment": "EQUITY", "updatedAt": updated,
                    "stocks": [v for k, v in book.items() if k.startswith(a["symbolFilter"])]}
    idx = lambda a: {"nseTimestamp": "09-Dec-2026 11:00:00", "updatedAt": updated, "indices": {
        "derivatives": [{"indexName": "NIFTY 50", "last": 25963.35, "previousClose": 25935.35, "percChange": 0.11}],
        "broad": [{"indexName": "INDIA VIX", "last": 14.44, "previousClose": 14.43, "percChange": 0.06}],
        "sectoral": [{"indexName": "NIFTY IT", "last": 35143.75, "previousClose": 34655.9, "percChange": 1.41}]}}
    return {"cm_get_equity_stocks": eq, "cm_get_live_indices": idx}


def test_cm_market_quotes_match_the_nse_snapshot_shape():
    import cm_market
    from market_intel import parse_index_quotes
    now = dt.datetime(2026, 12, 9, 11, 5, tzinfo=IST)
    for sse in (False, True):
        fake = _FakeMCP(_cm_tools(), sse=sse)
        c = cm_market.Client("https://example.test/mcp", post=fake)
        q, ad = cm_market.quotes(c, {"RELIANCE", "TCS", "360ONE"}, now)
        assert sorted(q.index) == ["360ONE", "RELIANCE", "TCS"]                  # RELAXO not wanted
        assert set(parse_index_quotes({"data": []})[0].columns) <= set(q.columns) | {"symbol"}
        r = q.loc["RELIANCE"]
        assert r["last"] == 1324.9 and r["prev_close"] == 1327.1 and r["pchange"] == -0.17 and r["value_cr"] == 12.5
        assert ad == {"advances": 1, "declines": 1, "unchanged": 1}
        assert fake.calls[0][0] == "initialize" and all(sid == "abc" for _, sid, _ in fake.calls[1:])
        assert sorted(p["arguments"]["symbolFilter"] for m, _, p in fake.calls if m == "tools/call") == ["3", "R", "T"]
    idx = cm_market.indices(c, now)
    assert idx["NIFTY 50"]["last"] == 25963.35 and idx["INDIA VIX"]["pchange"] == 0.06 and idx["NIFTY IT"]["prev_close"] == 34655.9


def test_cm_market_refuses_stale_or_thin_data():
    import cm_market
    now = dt.datetime(2026, 12, 9, 11, 5, tzinfo=IST)
    c = cm_market.Client("u", post=_FakeMCP(_cm_tools(updated="2026-12-09T05:00:00Z")))   # crawler 35 min behind
    q, _ = cm_market.quotes(c, {"RELIANCE", "TCS"}, now)
    assert q.empty and cm_market.indices(c, now) == {}
    c = cm_market.Client("u", post=_FakeMCP(_cm_tools()))
    q, _ = cm_market.quotes(c, {"RELIANCE"} | {f"X{i}" for i in range(10)}, now)          # covers far too few
    assert q.empty
    broken = cm_market.Client("u", post=lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    assert cm_market.quotes(broken, {"TCS"}, now)[0].empty and cm_market.indices(broken, now) == {}
    assert cm_market.from_env({}) is None and cm_market.from_env({"CM_MARKET_URL": " https://x/mcp "}).url == "https://x/mcp"


def test_live_prices_come_only_from_cm_market():
    import cm_market
    from live import live_prices
    now = dt.datetime(2026, 12, 9, 11, 5, tzinfo=IST)
    q, ad, src, sess = live_prices(cm_market.Client("u", post=_FakeMCP(_cm_tools())), {"RELIANCE", "TCS"}, now)
    assert src.startswith("cm-market") and sorted(q.index) == ["RELIANCE", "TCS"] and sess == dt.date(2026, 12, 9)
    stale = cm_market.Client("u", post=_FakeMCP(_cm_tools(updated="2026-12-08T10:00:00Z")))
    assert live_prices(stale, {"RELIANCE", "TCS"}, now)[0].empty                     # no NSE / Yahoo fallback
    assert live_prices(None, {"TCS"}, now)[2] is None


def test_cm_market_reports_the_session_its_prices_belong_to():
    import cm_market
    now = dt.datetime(2026, 12, 9, 11, 5, tzinfo=IST)
    tools = _cm_tools()
    old = tools["cm_get_equity_stocks"]
    tools["cm_get_equity_stocks"] = lambda a: {**old(a), "stocks": [dict(x, latestTimestamp="2026-12-08 16:00:28") for x in old(a)["stocks"]]}
    q, _ = cm_market.quotes(cm_market.Client("u", post=_FakeMCP(tools)), {"RELIANCE", "TCS"}, now)
    assert q.attrs["session_date"] == dt.date(2026, 12, 8)          # a holiday: the crawler still shows the last session


def test_slow_sources_refresh_every_15_minutes():
    from live import slow_due
    now = dt.datetime(2026, 12, 9, 11, 0, tzinfo=IST)
    assert slow_due(None, now) and slow_due({}, now)
    assert not slow_due({"at": "2026-12-09T10:50+05:30"}, now)
    assert slow_due({"at": "2026-12-09T10:45+05:30"}, now) and slow_due({"at": "2026-12-08T10:59+05:30"}, now)


# ---------------------------------------------------------------- live session: a 2-minute loop in one job
def test_live_session_updates_every_2_minutes_and_publishes_to_pages_every_10():
    import live_session as ls
    clock = [_ist("2026-12-09T09:05")]
    log = []

    def sleep_until(t):
        clock[0] = max(clock[0], t)

    def update():
        clock[0] += dt.timedelta(seconds=35)
        log.append(("update", clock[0]))
        return True
    end = ls.session_end(clock[0], dt.timedelta(minutes=335))
    assert end == _ist("2026-12-09T14:40")
    ls.run(lambda: clock[0], sleep_until, update, lambda: log.append(("fast", clock[0])),
           lambda: log.append(("main", clock[0])), lambda m: log.append(("warn", m)), end)
    ups = [t for k, t in log if k == "update"]
    assert len(ups) == 168 and all(dt.timedelta(minutes=2) - dt.timedelta(seconds=1) <= b - a <= dt.timedelta(minutes=2, seconds=1)
                                   for a, b in zip(ups, ups[1:]))
    assert sum(1 for k, _ in log if k == "fast") == 168
    mains = [t for k, t in log if k == "main"]
    assert 33 <= len(mains) <= 35 and log[-1][0] == "main"                 # ~every 10 min, and once at the end
    assert ls.session_end(_ist("2026-12-09T14:40"), dt.timedelta(minutes=335)) == _ist("2026-12-09T15:52")
    assert ls.session_end(_ist("2026-12-09T16:10"), dt.timedelta(minutes=335)) <= _ist("2026-12-09T16:10")


def test_live_session_warns_once_when_the_connector_fails_and_once_when_it_recovers():
    import live_session as ls
    clock = [_ist("2026-12-09T10:00")]
    results = iter([True] + [False] * 5 + [True] * 3)
    warns, fast = [], []

    def sleep_until(t):
        clock[0] = max(clock[0], t)
    ls.run(lambda: clock[0], sleep_until, lambda: next(results), lambda: fast.append(1), lambda: None, warns.append,
           _ist("2026-12-09T10:17"))
    assert len(fast) == 4 and len(warns) == 2 and "not updating" in warns[0] and "back" in warns[1]


def test_live_session_publishes_only_new_snapshots():
    import live_session as ls
    clock = [_ist("2026-12-09T15:40")]
    res = iter([True, None, None, True])          # None: live.py ran fine but had nothing new (e.g. after the close)
    fast = []

    def sleep_until(t):
        clock[0] = max(clock[0], t)
    ls.run(lambda: clock[0], sleep_until, lambda: next(res), lambda: fast.append(clock[0]), lambda: None,
           lambda m: fast.append("warn"), _ist("2026-12-09T15:48"))
    assert fast == [_ist("2026-12-09T15:40"), _ist("2026-12-09T15:46")]


def test_publish_to_the_live_branch_replaces_its_single_commit():
    import live_session as ls
    calls = []

    def req(method, path, body=None):
        calls.append((method, path, body))
        if method == "PATCH":
            return 422, {"message": "Reference does not exist"}
        return 201, {"sha": f"sha{len(calls)}"}
    assert ls.publish_branch(b'{"a": 1}', "live.json", req, branch="live-data")
    m = [(c[0], c[1]) for c in calls]
    assert m == [("POST", "git/blobs"), ("POST", "git/trees"), ("POST", "git/commits"),
                 ("PATCH", "git/refs/heads/live-data"), ("POST", "git/refs")]
    assert calls[2][2]["parents"] == [] and calls[3][2]["force"] is True        # no history piles up
    assert calls[1][2]["tree"][0]["path"] == "live.json" and calls[4][2]["ref"] == "refs/heads/live-data"


def test_live_push_to_main_rebuilds_on_the_latest_main_and_never_gets_stuck():
    # 10 Dec 2026: a rebase conflict on live.json left the checkout mid-rebase and every later push failed.
    import tempfile
    import live_session as ls
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    f = d / "live.json"
    f.write_text('{"generated_at": "15:00"}')
    origin = {"live.json": '{"generated_at": "14:41"}'}
    calls, pushes = [], []

    def git(*args, **kw):
        calls.append(args)
        if args[0] == "reset":
            f.write_text(origin["live.json"])       # a hard reset brings back main's (older) copy
        if args[0] == "push":
            if len(pushes) == 0:
                pushes.append("rejected")           # someone else pushed first
                return 1
            pushes.append(f.read_text())
        if args[:2] == ("diff", "--cached"):
            return 1
        if args[0] == "rebase":
            return 128                              # usually nothing to abort
        return 0
    assert ls.push_to_main(git, f, "Live test", wait=lambda: None)
    assert calls[0] == ("rebase", "--abort")
    assert not any(c[0] == "pull" for c in calls)
    assert pushes[-1] == '{"generated_at": "15:00"}'                # the newest snapshot wins, never main's older one
    assert f.read_text() == '{"generated_at": "15:00"}'
    assert sum(1 for c in calls if c[0] == "reset") == 2              # rebuilt on main's tip for each try

    calls.clear()
    assert ls.push_to_main(lambda *a, **k: (calls.append(a), 0)[1], f, "Live test", wait=lambda: None)
    assert not any(c[0] in ("commit", "push") for c in calls)          # nothing changed: nothing to commit
    assert not ls.push_to_main(lambda *a, **k: 1, f, "Live test", wait=lambda: None)
    assert f.read_text() == '{"generated_at": "15:00"}'                # a failed try never loses the snapshot

    # a checkout an older version left mid-rebase: live.json holds conflict markers, the abort brings back valid JSON
    f.write_text('<<<<<<< HEAD\n{"generated_at": "14:41"}\n=======\n{"generated_at": "14:42"}\n>>>>>>> x\n')
    pushed = []

    def git2(*args, **kw):
        if args[:2] == ("rebase", "--abort"):
            f.write_text('{"generated_at": "14:42"}')
        if args[0] == "push":
            pushed.append(f.read_text())
        return 1 if args[:2] == ("diff", "--cached") else 0
    assert ls.push_to_main(git2, f, "Live test", wait=lambda: None)
    assert pushed == ['{"generated_at": "14:42"}']


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
