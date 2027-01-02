"""Run: python -m pytest scanner -q   (or python scanner/test_funnel.py)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import datetime as dt  # noqa: E402

from demo import make_history, make_quality  # noqa: E402
from funnel import apply_quality, check_fundamentals, market_filter, run_funnel  # noqa: E402
from nse import parse_event_calendar, parse_rss, parse_sec_bhavdata, parse_sec_list, _collect_symbols  # noqa: E402
from notify import build_message  # noqa: E402

CFG = json.loads((Path(__file__).parent / "config.json").read_text())


TODAY = dt.date(2026, 11, 13)


def _result():
    hist, nifty, excluded, names = make_history()
    bands, results, funds = make_quality(TODAY)
    tech = run_funnel(hist, CFG, excluded, names, bands)
    picks, q = apply_quality(tech["candidates"], funds, results, TODAY, CFG)
    tech["picks"] = picks
    tech["funnel"] += [{"stage": k, "count": v} for k, v in q]
    return tech, nifty


def test_known_winners_and_losers():
    res, _ = _result()
    syms = {p["symbol"] for p in res["picks"]}
    assert "BRKOUT" in syms, syms
    assert "PULLBK" in syms, syms
    assert "LOWPX" in syms, "a liquid, fundamentally sound low-priced stock should be allowed"
    for bad in ("DOWNTR", "ILLIQ", "SURVL", "NOVOL", "WIDESTP", "LOWTHIN", "BAND5", "RESULTS", "WEAKFUND"):
        assert bad not in syms, f"{bad} should be filtered out"


def test_quality_flags_and_order():
    res, _ = _result()
    by = {p["symbol"]: p for p in res["picks"]}
    assert by["NODATA"]["fund_status"] == "unknown"
    assert by["BRKOUT"]["fund_status"] == "pass" and by["BRKOUT"]["next_results"] == "2026-12-13"
    assert by["LOWPX"]["low_priced"] is True
    statuses = [p["fund_status"] for p in res["picks"]]
    assert statuses == sorted(statuses, key=lambda s: s != "pass"), "verified picks must rank first"


def test_check_fundamentals_rules():
    good = {"roe": 0.2, "de": 0.5, "profitable": True, "mcap_cr": 1000, "sector": "Industrials"}
    assert check_fundamentals(good, CFG)[0] == "pass"
    assert check_fundamentals(dict(good, de=1.8), CFG)[0] == "fail"
    assert check_fundamentals(dict(good, profitable=False), CFG)[0] == "fail"
    assert check_fundamentals(dict(good, mcap_cr=200), CFG)[0] == "fail"
    assert check_fundamentals(dict(good, roe=None), CFG)[0] == "unknown"
    bank = dict(good, de=None, sector="Financial Services")
    assert check_fundamentals(bank, CFG)[0] == "pass", "D/E is skipped for banks/NBFCs"
    assert check_fundamentals({}, CFG)[0] == "unknown"
    # a results date today is inside the window; one beyond it is not
    c = [{"symbol": "A", "score": 1}, {"symbol": "B", "score": 2}]
    picks, _ = apply_quality(c, {"A": good, "B": good},
                             {"A": TODAY, "B": TODAY + dt.timedelta(days=CFG["results_window_days"] + 1)}, TODAY, CFG)
    assert [p["symbol"] for p in picks] == ["B"]


def test_setups_labelled():
    res, _ = _result()
    by = {p["symbol"]: p for p in res["picks"]}
    assert by["BRKOUT"]["setup"] == "Breakout from base"
    assert by["PULLBK"]["setup"] == "Pullback to support"


def test_risk_maths_match_planner_rules():
    res, _ = _result()
    risk_budget = CFG["capital"] * CFG["risk_pct"]
    max_pos = CFG["capital"] * CFG["max_position_pct"]
    for p in res["picks"]:
        r = p["entry"] - p["stop"]
        assert r > 0
        assert p["risk_pct"] <= CFG["max_stop_pct"] * 100 + 1e-9
        assert p["qty"] >= 1
        assert p["max_loss"] <= risk_budget + 1          # never more than 1% of capital
        assert p["capital"] <= max_pos + 1               # never more than 25% in one stock
        assert abs(p["target"] - (p["entry"] + 2 * r)) < 0.02


def test_funnel_is_monotonic():
    res, _ = _result()
    counts = [f["count"] for f in res["funnel"]]
    assert counts == sorted(counts, reverse=True), counts
    assert len(res["picks"]) <= CFG["top_n"]
    assert len(res["picks"]) <= counts[-1]


def test_market_filter():
    _, nifty = _result()
    assert market_filter(nifty)["ok"] is True
    falling = pd.Series(range(100, 0, -1), index=pd.bdate_range("2026-01-01", periods=100), dtype=float)
    assert market_filter(falling)["ok"] is False


def test_parsers():
    csv = (b"SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE,"
           b" AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
           b"RELIANCE, EQ, 13-Nov-2026, 1400, 1401, 1420, 1395, 1410, 1412, 1408, 1000000, 14080.5, 50000, 500000, 50\n"
           b"ABCBOND, N1, 13-Nov-2026, 100, 100, 100, 100, 100, 100, 100, 10, 0.01, 1, 10, 100\n")
    import datetime as dt
    df = parse_sec_bhavdata(csv, dt.date(2026, 11, 13))
    assert list(df["symbol"]) == ["RELIANCE"]
    assert abs(df["turnover_cr"].iloc[0] - 140.805) < 1e-6
    rss = b"""<rss><channel><item><title>Circular A</title><link>https://x/a</link>
    <pubDate>Thu, 12 Nov 2026 10:00:00 +0530</pubDate></item></channel></rss>"""
    items = parse_rss(rss)
    assert items[0]["title"] == "Circular A" and items[0]["published"] is not None
    assert _collect_symbols({"a": {"data": [{"symbol": "X "}, {"symbol": "Y"}]}}) == {"X", "Y"}
    sl = b"Symbol,Series,Security Name,Band,Remarks\nAAA,EQ,Aaa Ltd,20,\nBBB,EQ,Bbb Ltd,5,\nCCC,BE,Ccc Ltd,2,\n"
    assert parse_sec_list(sl) == {"AAA": 20.0, "BBB": 5.0}
    ev = [{"symbol": "AAA", "purpose": "Financial Results", "date": "20-Nov-2026"},
          {"symbol": "AAA", "purpose": "Financial Results/Dividend", "date": "18-Nov-2026"},
          {"symbol": "BBB", "purpose": "Fund Raising", "date": "19-Nov-2026"}]
    assert parse_event_calendar(ev) == {"AAA": dt.date(2026, 11, 18)}


def test_funds_are_recognised():
    from nse import is_fund
    for f in ("LIQUIDBEES", "LIQUID1", "CASHIETF", "MON100", "SBILIQETF", "GOLDBEES", "NIFTYBEES", "SETFNIF50", "BHARATBOND"):
        assert is_fund(f), f
    for st in ("RELIANCE", "GOLDIAM", "CASTROLIND", "APLAPOLLO", "MARKSANS", "GILLETTE", "MIDHANI", "ABSLAMC", "CAMS"):
        assert not is_fund(st), st


def test_message_builds():
    res, nifty = _result()
    res["market"] = market_filter(nifty)
    msg = build_message(res, CFG)
    assert "BRKOUT" in msg and len(msg) < 4096


def test_expected_session_handles_late_runs():
    from zoneinfo import ZoneInfo
    from run import expected_session
    ist = ZoneInfo("Asia/Kolkata")
    at = lambda *a: dt.datetime(*a, tzinfo=ist)
    assert expected_session(at(2026, 11, 20, 19, 30)) == dt.date(2026, 11, 20)   # Fri evening, on time
    assert expected_session(at(2026, 11, 21, 3, 56)) == dt.date(2026, 11, 20)    # Sat 4 am, late run
    assert expected_session(at(2026, 11, 17, 4, 0)) == dt.date(2026, 11, 16)     # Tue 4 am
    assert expected_session(at(2026, 11, 17, 12, 0)) == dt.date(2026, 11, 16)    # before publication
    assert expected_session(at(2026, 11, 16, 2, 0)) == dt.date(2026, 11, 13)     # Mon 2 am -> Friday


def test_missing_nse_file_alerts_once_when_overdue():
    import tempfile
    from run import missing_file_alert
    IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
    want, latest = dt.date(2026, 12, 8), dt.date(2026, 12, 7)
    with tempfile.TemporaryDirectory() as d:
        mark = Path(d) / "alerted.txt"
        early = dt.datetime(2026, 12, 8, 19, 40, tzinfo=IST)
        assert missing_file_alert(early, want, latest, mark, holidays=set()) is None        # may still be published
        late = dt.datetime(2026, 12, 9, 6, 3, tzinfo=IST)
        msg = missing_file_alert(late, want, latest, mark, holidays=set())
        assert msg and "2026-12-08" in msg
        assert missing_file_alert(late, want, latest, mark, holidays=set()) is None         # once per date
        mark.unlink()
        assert missing_file_alert(late, want, latest, mark, holidays={want}) is None        # NSE holiday: quiet


def test_trading_holidays_parse():
    from nse import parse_holidays
    data = {"CM": [{"tradingDate": "25-Dec-2026", "description": "Christmas"}, {"tradingDate": "bad"}]}
    assert parse_holidays(data) == {dt.date(2026, 12, 25)}
    assert parse_holidays(None) == set()


def test_holiday_file_is_not_a_session():
    """NSE can serve the previous session's file under a holiday's name (2026-11-24, Gurpurab)."""
    from nse import parse_udiff
    import io
    import zipfile
    csv = (b"SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE,"
           b" AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
           b"RELIANCE, EQ, 23-Nov-2026, 1400, 1401, 1420, 1395, 1410, 1412, 1408, 1000000, 14080.5, 50000, 500000, 50\n")
    assert parse_sec_bhavdata(csv, dt.date(2026, 11, 24)) is None
    assert len(parse_sec_bhavdata(csv, dt.date(2026, 11, 23))) == 1
    ud = (b"TradDt,SctySrs,TckrSymb,OpnPric,HghPric,LwPric,ClsPric,PrvsClsgPric,TtlTradgVol,TtlTrfVal\n"
          b"2026-11-23,EQ,RELIANCE,1401,1420,1395,1412,1400,1000000,1408000000\n")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", ud)
    assert parse_udiff(buf.getvalue(), dt.date(2026, 11, 24)) is None
    assert len(parse_udiff(buf.getvalue(), dt.date(2026, 11, 23))) == 1


def test_phantom_sessions_are_dropped():
    import numpy as np
    from nse import drop_stale_days
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2026-11-18", "2026-11-26")
    rows = []
    for s in range(80):
        px = 100.0
        for d in days:
            if d != pd.Timestamp("2026-11-24"):
                px *= 1 + rng.normal(0, 0.02)
                vol = int(rng.integers(1000, 9000))
            rows.append({"date": d, "symbol": f"S{s}", "open": px, "high": px * 1.01, "low": px * 0.99,
                         "close": px, "prev_close": np.nan, "volume": vol, "turnover_cr": 1.0})
    hist = pd.DataFrame(rows)
    out, stale = drop_stale_days(hist)
    assert stale == [dt.date(2026, 11, 24)]
    assert pd.Timestamp("2026-11-24") not in set(out["date"]) and out["date"].nunique() == len(days) - 1
    out2, stale2 = drop_stale_days(out)                  # clean data is left alone
    assert stale2 == [] and len(out2) == len(out)
    # a handful of illiquid stocks repeating a bar is normal and must not drop the day
    few = hist[hist["date"] != pd.Timestamp("2026-11-24")].copy()
    m = (few["date"] == pd.Timestamp("2026-11-25")) & few["symbol"].isin([f"S{i}" for i in range(5)])
    for i in range(5):
        prev = few[(few["symbol"] == f"S{i}") & (few["date"] == pd.Timestamp("2026-11-23"))].iloc[0]
        few.loc[m & (few["symbol"] == f"S{i}"), ["high", "low", "close", "volume"]] = \
            prev[["high", "low", "close", "volume"]].values
    assert drop_stale_days(few)[1] == []


def test_telegram_network_outage_does_not_crash_the_scan():
    # 2026-12-16: api.telegram.org was unreachable, send_telegram raised, the scan step failed
    # and the day's picks were never published. A failed alert must not stop the run.
    import os
    import notify
    import requests
    calls = []

    def down(*a, **k):
        calls.append(1)
        raise requests.exceptions.ConnectionError("Network is unreachable")

    old_post, old_sleep = notify.requests.post, notify.time.sleep
    old_env = {k: os.environ.get(k) for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")}
    os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"] = "123456:" + "a" * 35, "42"
    notify.requests.post, notify.time.sleep = down, lambda s: None
    try:
        assert notify.send_telegram("hello") is False       # reports failure, does not raise
        assert len(calls) == 3                               # retried twice before giving up
        calls.clear()
        ok = {"n": 0}

        class R:
            status_code, text = 200, ""

        def flaky(*a, **k):                                  # one blip, then delivered
            ok["n"] += 1
            if ok["n"] == 1:
                raise requests.exceptions.Timeout("slow")
            return R()
        notify.requests.post = flaky
        assert notify.send_telegram("hello") is True and ok["n"] == 2
    finally:
        notify.requests.post, notify.time.sleep = old_post, old_sleep
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_missing_nifty_close_is_refetched_on_the_next_run():
    """NSE publishes the index file after the stock file, so an early scan can store a day without its Nifty
    close (2026-12-15). Later runs must fill the hole, or the 50/200-day averages stay wrong for months."""
    import tempfile
    import run

    class FakeNSE:
        index_ready = False
        asked = []

        def bhavcopy(self, d):
            if d != dt.date(2026, 12, 15):
                return None
            return pd.DataFrame({"date": pd.Timestamp(d), "symbol": ["AAA"], "open": [10.0], "high": [11.0], "low": [9.0],
                                 "close": [10.5], "prev_close": [10.0], "volume": [100]})

        def nifty_close(self, d):
            self.asked.append(d)
            return 25800.0 if self.index_ready else None

    old = run.CACHE, run.HIST, run.NIFTY
    with tempfile.TemporaryDirectory() as tmp:
        run.CACHE = Path(tmp); run.HIST = run.CACHE / "h.csv.gz"; run.NIFTY = run.CACHE / "n.csv"
        try:
            pd.DataFrame({"date": ["2026-12-14"], "symbol": ["AAA"], "open": [10.0], "high": [10.2], "low": [9.8],
                          "close": [10.0], "prev_close": [9.9], "volume": [90]}).to_csv(run.HIST, index=False, compression="gzip")
            pd.DataFrame({"date": ["2026-12-14"], "close": [25931.5]}).to_csv(run.NIFTY, index=False)
            cfg = {"history_trading_days": 300, "backfill_calendar_days": 430}
            nse = FakeNSE()
            _, nifty = run.update_history(nse, cfg, dt.date(2026, 12, 15))
            assert pd.Timestamp("2026-12-15") not in nifty.index
            nse.index_ready = True
            _, nifty = run.update_history(nse, cfg, dt.date(2026, 12, 15))
            assert nifty[pd.Timestamp("2026-12-15")] == 25800.0
            assert list(nifty.index) == sorted(nifty.index) and nifty[pd.Timestamp("2026-12-14")] == 25931.5
            nse.asked.clear()
            run.update_history(nse, cfg, dt.date(2026, 12, 15))
            assert nse.asked == []                       # nothing missing: no extra requests
        finally:
            run.CACHE, run.HIST, run.NIFTY = old


def test_results_history_keeps_every_board_meeting_date_seen_point_in_time():
    """Post-results drift needs a results-date history that was known at the time: each date the event calendar
    showed, with the first and last day it was seen. Nothing is ever dropped; a moved meeting keeps both dates."""
    import tempfile
    from results_history import record
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "results_history.json"
        record(p, {"AAA": dt.date(2027, 1, 15), "BBB": dt.date(2027, 1, 20)}, dt.date(2027, 1, 5))
        record(p, {"AAA": dt.date(2027, 1, 15), "BBB": dt.date(2027, 1, 22)}, dt.date(2027, 1, 6))
        doc = record(p, {}, dt.date(2027, 1, 7))                 # calendar unavailable: nothing changes
        assert doc == json.loads(p.read_text())
        assert doc["events"]["AAA"] == {"2027-01-15": ["2027-01-05", "2027-01-06"]}
        assert doc["events"]["BBB"] == {"2027-01-20": ["2027-01-05", "2027-01-05"],
                                        "2027-01-22": ["2027-01-06", "2027-01-06"]}
        assert doc["days_recorded"] == ["2027-01-05", "2027-01-06"]
        record(p, {"AAA": dt.date(2027, 1, 15)}, dt.date(2027, 1, 6))   # backup run, same day: no duplicate day
        assert json.loads(p.read_text())["days_recorded"] == ["2027-01-05", "2027-01-06"]


def test_holiday_names_parse():
    from nse import parse_holiday_names
    data = {"CM": [{"tradingDate": "21-Oct-2025", "description": "Diwali Laxmi Pujan*"},
                   {"tradingDate": "25-Dec-2026", "description": "Christmas"}, {"tradingDate": "bad"}]}
    assert parse_holiday_names(data) == {dt.date(2025, 10, 21): "Diwali Laxmi Pujan*",
                                         dt.date(2026, 12, 25): "Christmas"}
    assert parse_holiday_names(None) == {}


def test_data_audit_nifty_closes_against_yahoo():
    """Every NSE Nifty close in the last 60 sessions is compared with Yahoo's ^NSEI. A difference is reported with both
    values and never 'fixed'; a session one source has and the other lacks is reported too."""
    from data_audit import audit_nifty
    days = pd.bdate_range("2026-09-01", periods=70)
    nse = pd.Series([25000.0 + i for i in range(70)], index=days)
    yahoo = nse.copy()
    yahoo.iloc[-5] += 40.0                        # a real mismatch
    yahoo.iloc[-3] += 0.5                         # within tolerance (0.01%)
    yahoo = yahoo.drop(days[-10])                 # Yahoo lacks a session
    nse = nse.drop(days[-20])                     # NSE lacks one Yahoo has
    c = audit_nifty(nse, yahoo)
    assert c["name"] == "nifty_close" and c["compared"] == 59 and c["status"] == "mismatch"
    kinds = {(m["date"], m["kind"]) for m in c["mismatches"]}
    assert kinds == {(days[-5].date().isoformat(), "value"), (days[-10].date().isoformat(), "missing_in_yahoo"),
                     (days[-20].date().isoformat(), "missing_in_nse")}
    v = next(m for m in c["mismatches"] if m["kind"] == "value")
    assert v["nse"] == nse.iloc[-5] and v["yahoo"] == nse.iloc[-5] + 40.0
    assert audit_nifty(nse, nse)["status"] == "ok"
    assert audit_nifty(nse, pd.Series(dtype=float))["status"] == "unavailable"


def test_data_audit_sessions_against_nse_holiday_list():
    """A stored session on an NSE holiday (other than the Diwali Muhurat session) or a missing weekday that is not a
    holiday is a data bug."""
    from data_audit import audit_sessions
    days = list(pd.bdate_range("2026-12-01", "2026-12-24"))
    stored = [d for d in days if d != pd.Timestamp("2026-12-10")]          # a weekday missing, not a holiday
    stored.append(pd.Timestamp("2026-12-25"))                             # a session stored on Christmas
    holidays = {dt.date(2026, 12, 25): "Christmas"}
    c = audit_sessions(stored, holidays, today=dt.date(2026, 12, 26))
    got = {(m["date"], m["kind"]) for m in c["mismatches"]}
    assert got == {("2026-12-10", "missing_session"), ("2026-12-25", "session_on_holiday")}
    assert c["status"] == "mismatch"
    ok = audit_sessions([d for d in days], holidays, today=dt.date(2026, 12, 26))
    assert ok["status"] == "ok" and ok["mismatches"] == []
    muhurat = audit_sessions(days, {**holidays, dt.date(2026, 12, 9): "Diwali Laxmi Pujan"}, today=dt.date(2026, 12, 26))
    assert muhurat["status"] == "ok" and muhurat["notes"]                 # Muhurat trading is a real session
    assert audit_sessions(days, {}, today=dt.date(2026, 12, 26))["status"] == "unavailable"
    # today's file not yet published is not a gap
    assert audit_sessions(days[:-1], holidays, today=dt.date(2026, 12, 24))["status"] == "ok"


def test_corporate_actions_parse():
    """NSE's corporate-action JSON → split/bonus price factors (prices before the ex-date × factor)."""
    from nse import parse_corporate_actions
    data = [
        {"symbol": "AAA", "series": "EQ", "exDate": "15-Dec-2026",
         "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"},
        {"symbol": "BBB", "series": "EQ", "exDate": "16-Dec-2026", "subject": "Bonus 1:1"},
        {"symbol": "CCC", "series": "EQ", "exDate": "17-Dec-2026", "subject": "Bonus 1:2"},
        {"symbol": "DDD", "series": "EQ", "exDate": "18-Dec-2026", "subject": "Fv Splt Frm Rs 5 To Re 1"},
        {"symbol": "EEE", "series": "EQ", "exDate": "18-Dec-2026", "subject": "Rights 1:5 @ Premium Rs 100/-"},
        {"symbol": "FFF", "series": "EQ", "exDate": "18-Dec-2026", "subject": "Interim Dividend - Rs 5 Per Share"},
        {"symbol": "GGG", "series": "BE", "exDate": "18-Dec-2026", "subject": "Bonus 1:1"},       # not EQ
        {"symbol": "HHH", "series": "EQ", "exDate": "-", "subject": "Bonus 1:1"},                # no date
    ]
    got = {(a["symbol"], a["ex_date"].isoformat()): (a["kind"], a["factor"]) for a in parse_corporate_actions(data)}
    assert got[("AAA", "2026-12-15")] == ("split", 0.2)
    assert got[("BBB", "2026-12-16")] == ("bonus", 0.5)
    assert abs(got[("CCC", "2026-12-17")][1] - 2 / 3) < 1e-9 and got[("CCC", "2026-12-17")][0] == "bonus"
    assert got[("DDD", "2026-12-18")] == ("split", 0.2)
    assert got[("EEE", "2026-12-18")] == ("other", None) and got[("FFF", "2026-12-18")] == ("other", None)
    assert not any(s in ("GGG", "HHH") for s, _ in got)
    assert parse_corporate_actions(None) == [] and parse_corporate_actions({"bad": 1}) == []


def test_data_audit_corporate_actions_against_nse_list():
    """Every split/bonus adjustment the scan applies (from NSE's adjusted previous close) is matched against NSE's
    corporate-action list: an adjustment NSE doesn't list, a listed split/bonus the scan missed, or a different
    ratio is a data bug. A jump on a listed rights issue / demerger / dividend is noted, not flagged."""
    from data_audit import audit_corporate_actions
    days = pd.bdate_range("2026-11-02", periods=40)
    rows = []

    def add(sym, closes, pcs):
        for d, c, pc in zip(days, closes, pcs):
            rows.append({"date": d.strftime("%Y-%m-%d"), "symbol": sym, "close": c, "prev_close": pc})

    flat = [100.0] * 40

    def closes_with(i, f):
        return [100.0 * (f if k >= i else 1.0) for k in range(40)]

    def pcs(closes, i=None, f=1.0):              # NSE's previous close: yesterday's close, adjusted by f on day i
        return [closes[0]] + [closes[k - 1] * (f if k == i else 1.0) for k in range(1, 40)]

    c = closes_with(10, 0.2); add("SPLIT", c, pcs(c, 10, 0.2))      # listed split 10→2, adjusted: ok
    c = closes_with(15, 0.5); add("MISSED", c, pcs(c))               # listed bonus, PC not adjusted
    c = closes_with(20, 0.5); add("GHOST", c, pcs(c, 20, 0.5))       # adjusted, nothing listed
    c = closes_with(25, 0.4); add("RATIO", c, pcs(c, 25, 0.4))       # listed bonus 1:1 (0.5) but 0.4 applied
    c = closes_with(30, 0.9); add("RIGHTS", c, pcs(c, 30, 0.9))      # rights issue: real, listed as 'other'
    for k in range(10):
        add(f"Z{k}", flat, flat)
    hist = pd.DataFrame(rows)
    A = lambda s, i, kind, f: {"symbol": s, "ex_date": days[i].date(), "kind": kind, "factor": f, "subject": kind}
    actions = [A("SPLIT", 10, "split", 0.2), A("MISSED", 15, "bonus", 0.5), A("RATIO", 25, "bonus", 0.5),
               A("RIGHTS", 30, "other", None), A("NOTHERE", 12, "split", 0.1),
               {**A("SPLIT", 0, "split", 0.5), "ex_date": dt.date(2025, 1, 6)}]       # outside the window
    c = audit_corporate_actions(hist, actions)
    got = {(m["symbol"], m["kind"]) for m in c["mismatches"]}
    assert got == {("MISSED", "missed_action"), ("GHOST", "unexplained_adjustment"), ("RATIO", "ratio")}, got
    r = next(m for m in c["mismatches"] if m["kind"] == "ratio")
    assert r["applied"] == 0.4 and r["nse"] == 0.5 and r["date"] == days[25].date().isoformat()
    assert c["compared"] == 3 and c["status"] == "mismatch"                # SPLIT, MISSED, RATIO
    assert any("RIGHTS" in n for n in c["notes"])
    assert audit_corporate_actions(hist, None)["status"] == "unavailable"
    ok = hist[hist["symbol"].isin(["SPLIT", "RIGHTS"] + [f"Z{k}" for k in range(10)])]
    assert audit_corporate_actions(ok, actions)["status"] == "ok"


def test_listed_split_bonus_adjusts_prices_when_nse_previous_close_is_raw():
    """Found by the data audit on 2026-12-31: NSE's daily file (sec_bhavdata_full) carries the raw previous close on
    an ex-date, so 19 listed splits/bonuses in 60 sessions were never adjusted (TECHM 1:1 bonus showed as a -51% day,
    BOSCHLTD 5:1 split as -95%). The factor now comes from NSE's corporate-action list, applied only where the raw
    previous close is unadjusted and the listed ratio explains the day's price move; the stored file stays raw."""
    from corp_actions import apply_listed
    from data_audit import audit_corporate_actions
    from strategy import build_panel
    days = pd.bdate_range("2026-11-02", periods=30)
    rows = []

    def add(sym, closes, pcs):
        for d, c, pc in zip(days, closes, pcs):
            rows.append({"date": d, "symbol": sym, "open": c, "high": c, "low": c, "close": c, "prev_close": pc,
                         "volume": 1000.0, "turnover_cr": 10.0})

    def series(i, f):
        return [1800.0 * (f if k >= i else 1.0) for k in range(30)]

    def raw_pcs(c):
        return [c[0]] + c[:-1]
    c = series(10, 0.5); add("BONUS", c, raw_pcs(c))                         # 1:1 bonus, raw previous close
    c = series(12, 0.2); pc = raw_pcs(c); pc[12] = c[11] * 0.2; add("ADJ", c, pc)   # NSE already adjusted
    c = [1800.0] * 30; add("MOVED", c, raw_pcs(c))                            # listed, but no move: ex-date wrong
    c = [550.0] * 20 + [525.0] * 10; add("SMALL", c, raw_pcs(c))             # 1:10 bonus on a +5% day: still applied
    for k in range(10):
        add(f"Z{k}", [100.0] * 30, [100.0] * 30)
    hist = pd.DataFrame(rows)
    actions = [{"symbol": "BONUS", "ex_date": days[10].date(), "kind": "bonus", "factor": 0.5, "subject": "Bonus 1:1"},
               {"symbol": "ADJ", "ex_date": days[12].date(), "kind": "split", "factor": 0.2, "subject": "split"},
               {"symbol": "MOVED", "ex_date": days[15].date(), "kind": "bonus", "factor": 0.5, "subject": "Bonus 1:1"},
               {"symbol": "SMALL", "ex_date": days[20].date(), "kind": "bonus", "factor": 10 / 11, "subject": "1:10"},
               {"symbol": "GONE", "ex_date": days[5].date(), "kind": "split", "factor": 0.1, "subject": "split"}]
    before = build_panel(hist)["C"]
    assert before["BONUS"].iloc[9] == 1800.0                                  # the bug: the old price is unadjusted
    adj, applied, skipped = apply_listed(hist, actions)
    P = build_panel(adj)
    assert P["C"]["BONUS"].iloc[9] == 900.0 and P["C"]["BONUS"].iloc[-1] == 900.0
    assert P["C"]["BONUS"].pct_change().abs().max() < 1e-9                   # no fake -50% day
    assert P["C"]["ADJ"].iloc[11] == 360.0                                    # NSE's own adjustment, not doubled
    assert P["C"]["MOVED"].iloc[0] == 1800.0                                  # a factor the prices reject is not applied
    assert [a["symbol"] for a in applied] == ["BONUS", "SMALL"]
    assert [s["symbol"] for s in skipped] == ["MOVED"]
    assert hist.loc[(hist["symbol"] == "BONUS") & (hist["date"] == days[10]), "prev_close"].iloc[0] == 1800.0
    assert apply_listed(hist, None)[0] is hist and apply_listed(hist, [])[1] == []
    audit = audit_corporate_actions(adj, actions)
    assert {(m["symbol"], m["kind"]) for m in audit["mismatches"]} == {("MOVED", "missed_action")}
    assert any("BONUS" in n and "NSE's list" in n for n in audit["notes"])


def test_split_and_bonus_listed_separately_on_one_ex_date_combine():
    """Found by the data audit on 2027-01-01: BOSCHLTD's 10→2 split and 3:1 bonus went ex on the same day
    (2026-12-23) as two rows of NSE's list. apply_listed kept only the last row (×0.25 instead of ×0.2 × 0.25 = ×0.05),
    so the chart and strategies saw a fake -76% day; the audit compared against the other row (×0.2) and flagged it.
    Both must use the product of the listed factors for one symbol and ex-date; a combined row (kind 'split+bonus')
    is not counted twice alongside its parts."""
    from corp_actions import apply_listed, combine_listed
    from data_audit import audit_corporate_actions
    from strategy import build_panel
    days = pd.bdate_range("2026-12-01", periods=20)
    rows = []

    def add(sym, closes):
        pcs = [closes[0]] + closes[:-1]                                      # raw previous close on the ex-date
        for d, c, pc in zip(days, closes, pcs):
            rows.append({"date": d, "symbol": sym, "open": c, "high": c, "low": c, "close": c, "prev_close": pc,
                         "volume": 1000.0, "turnover_cr": 10.0})
    add("BOTH", [54000.0] * 10 + [2700.0] * 10)                              # ×0.05 on day 10
    add("DUP", [1000.0] * 12 + [250.0] * 8)                                  # one action listed twice (parts + combined)
    for k in range(10):
        add(f"Z{k}", [100.0] * 20)
    hist = pd.DataFrame(rows)
    d10, d12 = days[10].date(), days[12].date()
    actions = [{"symbol": "BOTH", "ex_date": d10, "kind": "split", "factor": 0.2,
                "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"},
               {"symbol": "BOTH", "ex_date": d10, "kind": "bonus", "factor": 0.25, "subject": "Bonus 3:1"},
               {"symbol": "DUP", "ex_date": d12, "kind": "split+bonus", "factor": 0.25, "subject": "both"},
               {"symbol": "DUP", "ex_date": d12, "kind": "split", "factor": 0.5, "subject": "split"},
               {"symbol": "DUP", "ex_date": d12, "kind": "bonus", "factor": 0.5, "subject": "Bonus 1:1"}]
    comb = {(a["symbol"], a["ex_date"]): a for a in combine_listed(actions)}
    assert abs(comb[("BOTH", d10)]["factor"] - 0.05) < 1e-12 and comb[("BOTH", d10)]["kind"] == "split+bonus"
    assert "Bonus 3:1" in comb[("BOTH", d10)]["subject"] and "Split" in comb[("BOTH", d10)]["subject"]
    assert abs(comb[("DUP", d12)]["factor"] - 0.25) < 1e-12 and len(comb) == 2
    adj, applied, skipped = apply_listed(hist, actions)
    P = build_panel(adj)
    assert abs(P["C"]["BOTH"].iloc[9] - 2700.0) < 1e-6                       # not 13,500 (the -80% fake day)
    assert P["C"]["BOTH"].pct_change().abs().max() < 1e-9
    assert abs(P["C"]["DUP"].iloc[11] - 250.0) < 1e-6                        # not ×0.0625
    assert sorted(a["symbol"] for a in applied) == ["BOTH", "DUP"] and not skipped
    audit = audit_corporate_actions(adj, actions)
    assert audit["status"] == "ok", audit["mismatches"]
    assert audit["compared"] == 2


def test_corporate_action_store_backfills_the_history_window_and_keeps_point_in_time():
    """NSE's split/bonus list is kept in docs/data/corporate_actions.json for the whole price-history window (the
    adjustment must reach back as far as the prices do): a one-time backfill in monthly chunks, then the recent
    window each run; first_seen records when the app first saw each action; a refused chunk is retried next run."""
    import tempfile
    from corp_actions import refresh
    calls = []

    class FakeNSE:
        def __init__(self, refuse=()):
            self.refuse = set(refuse)

        def corporate_actions(self, start, end):
            calls.append((start, end))
            if any(start <= r <= end for r in self.refuse):
                return None
            out = []
            for sym, ex, f in [("OLD", dt.date(2026, 1, 15), 0.5), ("NEW", dt.date(2026, 12, 23), 0.2)]:
                if start <= ex <= end:
                    out.append({"symbol": sym, "ex_date": ex, "kind": "split", "factor": f, "subject": "s"})
            if start <= dt.date(2026, 12, 1) <= end:
                out.append({"symbol": "DIV", "ex_date": dt.date(2026, 12, 1), "kind": "other", "factor": None,
                            "subject": "Dividend"})
            return out

    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "corporate_actions.json"
        acts = refresh(FakeNSE(refuse=[dt.date(2026, 6, 10)]), p, dt.date(2025, 11, 1), dt.date(2026, 12, 31),
                       recent_from=dt.date(2026, 10, 1), today=dt.date(2026, 12, 31))
        assert all((e - s).days <= 31 for s, e in calls)
        doc = json.loads(p.read_text())
        assert doc["covered"][0] > "2026-06-10"                               # contiguous to the end only
        assert {a["symbol"] for a in acts} == {"NEW"}                        # OLD lies in the gap before coverage
        calls.clear()
        acts = refresh(FakeNSE(), p, dt.date(2025, 11, 1), dt.date(2026, 12, 31),
                       recent_from=dt.date(2026, 10, 1), today=dt.date(2027, 1, 1))
        doc = json.loads(p.read_text())
        assert doc["covered"] == ["2025-11-01", "2026-12-31"]
        assert {a["symbol"] for a in acts} == {"OLD", "NEW"} and all(a["factor"] for a in acts)
        new = next(a for a in doc["actions"] if a["symbol"] == "NEW")
        assert new["first_seen"] == "2026-12-31" and new["ex_date"] == "2026-12-23"
        calls.clear()
        refresh(FakeNSE(refuse=[dt.date(2026, 11, 15)]), p, dt.date(2025, 11, 1), dt.date(2026, 12, 31),
                recent_from=dt.date(2026, 10, 1), today=dt.date(2027, 1, 2))
        assert min(s for s, _ in calls) >= dt.date(2026, 10, 1)              # covered: only the recent window
        assert len(json.loads(p.read_text())["actions"]) == 2                # a refused chunk never drops rows


def test_scan_and_backtest_apply_the_listed_actions_and_survive_nse_refusing():
    """The scan and the backtest both call with_listed_actions on their price history: listed factors are applied,
    and NSE refusing (or anything failing) leaves the history as it was and the run going."""
    import tempfile
    from corp_actions import with_listed_actions
    days = pd.bdate_range("2026-11-02", periods=70)
    c = [200.0 if k < 65 else 100.0 for k in range(70)]
    hist = pd.DataFrame({"date": days, "symbol": "TECHM", "close": c, "prev_close": [c[0]] + c[:-1]})

    class Up:
        def corporate_actions(self, s, e):
            ex = days[65].date()
            return [{"symbol": "TECHM", "ex_date": ex, "kind": "bonus", "factor": 0.5, "subject": "Bonus 1:1"}] \
                if s <= ex <= e else []

    class Down:
        def corporate_actions(self, s, e):
            raise OSError("NSE down")
    with tempfile.TemporaryDirectory() as t:
        out = with_listed_actions(Up(), hist, Path(t) / "ca.json", dt.date(2027, 2, 8))
        assert out["prev_close"].iloc[65] == 100.0 and out["pc_from_list"].sum() == 1
        assert with_listed_actions(Down(), hist, Path(t) / "x.json", dt.date(2027, 2, 8)) is hist


def test_data_audit_stock_close_sample_rotates_over_the_universe():
    """A fixed-size sample each day, chosen by date alone (never by results), that covers every symbol over a cycle."""
    from data_audit import sample_symbols
    syms = [f"S{i:03d}" for i in range(230)]
    a = sample_symbols(syms, dt.date(2026, 12, 30), n=50)
    assert len(a) == 50 and a == sample_symbols(list(reversed(syms)), dt.date(2026, 12, 30), n=50)
    seen = set()
    for k in range(5):
        seen |= set(sample_symbols(syms, dt.date(2026, 12, 30) + dt.timedelta(days=k), n=50))
    assert seen == set(syms)
    assert sorted(sample_symbols(syms[:10], dt.date(2026, 12, 30), n=50)) == syms[:10]


def test_data_audit_stock_closes_against_yahoo():
    """Stored NSE closes (bhavcopy) vs Yahoo's .NS closes for a sample, last 20 sessions. Yahoo's Close is
    split-adjusted, so only days from the scan's last split/bonus adjustment on are compared. A value off by more than
    0.1% (or one 5-paise tick), or a traded day Yahoo has and the store lacks, is a mismatch; a day Yahoo lacks or a
    symbol Yahoo doesn't carry is a note (a gap in the second source, not in ours)."""
    from data_audit import audit_stock_closes
    days = pd.bdate_range("2026-11-02", periods=30)
    rows = []

    def add(sym, closes, pcs=None):
        pcs = pcs or [closes[0]] + closes[:-1]
        for d, c, pc in zip(days, closes, pcs):
            rows.append({"date": d.strftime("%Y-%m-%d"), "symbol": sym, "close": c, "prev_close": pc})

    base = [100.0 + k for k in range(30)]
    for s in ("OK", "OFF", "GAPY", "GAPN", "NOYAHOO", "TINY"):
        add(s, base if s != "TINY" else [2.0] * 30)
    split = [500.0] * 25 + [100.0] * 5                    # 5:1 split on day 25, adjusted in prev_close
    add("SPLIT", split, [500.0] + [500.0] * 24 + [100.0] * 5)
    hist = pd.DataFrame(rows)
    hist = hist[~((hist["symbol"] == "GAPN") & (hist["date"] == days[-4].strftime("%Y-%m-%d")))]

    def yf_frame(closes, vol=1000):
        return pd.DataFrame({"Close": closes, "Volume": [vol] * len(closes)}, index=days[: len(closes)])
    y = {"OK": yf_frame(base), "TINY": yf_frame([2.04] * 30)}       # 4 paise off on ₹2: within one tick
    off = list(base); off[-2] *= 1.01; y["OFF"] = yf_frame(off)
    y["GAPY"] = yf_frame(base).drop(days[-6])
    y["GAPN"] = yf_frame(base)                                      # Yahoo has a traded day the store lacks
    y["SPLIT"] = yf_frame([100.0] * 30)                             # Yahoo back-adjusted the split: pre-split days skipped
    y["NOYAHOO"] = pd.DataFrame()
    c = audit_stock_closes(hist, y)
    got = {(m["symbol"], m["kind"]) for m in c["mismatches"]}
    assert got == {("OFF", "value"), ("GAPN", "missing_in_nse")}, got
    v = next(m for m in c["mismatches"] if m["kind"] == "value")
    assert v["date"] == days[-2].date().isoformat() and v["nse"] == base[-2] and v["yahoo"] == round(base[-2] * 1.01, 2)
    assert any("GAPY" in n for n in c["notes"]) and any("NOYAHOO" in n for n in c["notes"])
    assert c["symbols"] == 6 and c["status"] == "mismatch"           # NOYAHOO not counted as compared
    assert c["compared"] == 20 * 3 + 19 + 19 + 5                     # OK OFF TINY, GAPN 19, GAPY 19, SPLIT 5 post-split
    assert audit_stock_closes(hist, {})["status"] == "unavailable"
    clean = audit_stock_closes(hist, {k: y[k] for k in ("OK", "TINY", "SPLIT")})
    assert clean["status"] == "ok" and clean["mismatches"] == []


def test_parsers_record_symbols_traded_outside_the_eq_series():
    """The scan stores EQ only. A stock moved to the trade-for-trade BE/BZ series (BGRENERGY, ZEEMEDIA, PKTEA,
    UYFINCORP in Dec 2026) vanishes from the store, so each parser also records who traded in another series."""
    from nse import parse_old_bhav, parse_udiff
    import io
    import zipfile
    csv = (b"SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE,"
           b" AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
           b"RELIANCE, EQ, 13-Nov-2026, 1400, 1401, 1420, 1395, 1410, 1412, 1408, 1000000, 14080.5, 50000, 500000, 50\n"
           b"ZEEMEDIA, BE, 13-Nov-2026, 6, 6, 6, 6, 6, 6, 6, 100, 0.01, 1, 10, 100\n"
           b"DUAL, EQ, 13-Nov-2026, 10, 10, 10, 10, 10, 10, 10, 100, 0.01, 1, 10, 100\n"
           b"DUAL, BL, 13-Nov-2026, 10, 10, 10, 10, 10, 10, 10, 100, 0.01, 1, 10, 100\n")
    df = parse_sec_bhavdata(csv, dt.date(2026, 11, 13))
    assert sorted(df["symbol"]) == ["DUAL", "RELIANCE"]
    assert df.attrs["other_series"] == {"ZEEMEDIA": "BE"}          # DUAL also traded EQ: stored, not listed
    ud = (b"TradDt,SctySrs,TckrSymb,OpnPric,HghPric,LwPric,ClsPric,PrvsClsgPric,TtlTradgVol,TtlTrfVal\n"
          b"2026-11-23,EQ,RELIANCE,1401,1420,1395,1412,1400,1000000,1408000000\n"
          b"2026-11-23,BZ,LAL,9,9,9,9,9,100,900\n")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", ud)
    assert parse_udiff(buf.getvalue(), dt.date(2026, 11, 23)).attrs["other_series"] == {"LAL": "BZ"}
    old = (b"SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP\n"
           b"RELIANCE,EQ,1,1,1,1,1,1,10,10,03-JAN-2023\nPKTEA,BE,7,7,7,7,7,7,10,70,03-JAN-2023\n")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("y.csv", old)
    assert parse_old_bhav(buf.getvalue(), dt.date(2023, 1, 3)).attrs["other_series"] == {"PKTEA": "BE"}


def test_history_keeps_the_other_series_record_beside_the_eq_store():
    """update_history writes who traded outside EQ per day (cache series.csv.gz, last 60 sessions), backfilling the
    audit's 20-session window once when the record is new; the EQ price store itself is unchanged."""
    import tempfile
    import run

    class FakeNSE:
        asked = []

        def bhavcopy(self, d):
            self.asked.append(d)
            df = pd.DataFrame({"date": pd.Timestamp(d), "symbol": ["AAA"], "open": [10.0], "high": [11.0],
                               "low": [9.0], "close": [10.5], "prev_close": [10.0], "volume": [100]})
            df.attrs["other_series"] = {"ZEEMEDIA": "BE"}
            return df

        def nifty_close(self, d):
            return 25800.0

    days = pd.bdate_range("2026-11-02", "2026-12-14")
    old = run.CACHE, run.HIST, run.NIFTY
    with tempfile.TemporaryDirectory() as tmp:
        run.CACHE = Path(tmp); run.HIST = run.CACHE / "h.csv.gz"; run.NIFTY = run.CACHE / "n.csv"
        try:
            pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "symbol": "AAA", "open": 10.0, "high": 10.2, "low": 9.8,
                          "close": 10.0, "prev_close": 10.0, "volume": 90}).to_csv(run.HIST, index=False,
                                                                                    compression="gzip")
            pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "close": 25900.0}).to_csv(run.NIFTY, index=False)
            cfg = {"history_trading_days": 300, "backfill_calendar_days": 430}
            nse = FakeNSE()
            hist, _ = run.update_history(nse, cfg, dt.date(2026, 12, 15))
            assert set(hist["symbol"]) == {"AAA"}                       # BE rows never enter the price store
            s = run.load_other_series()
            assert set(s["symbol"]) == {"ZEEMEDIA"} and set(s["series"]) == {"BE"}
            got = sorted(pd.to_datetime(s["date"]).dt.date.unique())
            assert len(got) == 20 and got[-1] == dt.date(2026, 12, 15)   # 19 backfilled + the new day
            nse.asked.clear()
            run.update_history(nse, cfg, dt.date(2026, 12, 16))
            assert nse.asked == [dt.date(2026, 12, 16)]                 # record exists: no second backfill
            assert len(pd.to_datetime(run.load_other_series()["date"]).dt.date.unique()) == 21
        finally:
            run.CACHE, run.HIST, run.NIFTY = old


def test_data_audit_notes_days_traded_outside_eq_instead_of_flagging_them():
    """A day Yahoo has but the store lacks is a mismatch, unless NSE's own file shows the stock traded in another
    series that day (BE/BZ trade-for-trade): then it is noted, because the scan keeps EQ only by design."""
    from data_audit import audit_stock_closes
    days = pd.bdate_range("2026-12-01", periods=25)
    hist = pd.DataFrame([{"date": d.strftime("%Y-%m-%d"), "symbol": s, "close": 10.0, "prev_close": 10.0}
                         for d in days for s in ("AAA", "MOVED")
                         if not (s == "MOVED" and d >= days[-6])])       # MOVED left EQ for the last 6 sessions
    hist = hist[~((hist["symbol"] == "AAA") & (hist["date"] == days[-3].strftime("%Y-%m-%d")))]
    y = {s: pd.DataFrame({"Close": 10.0, "Volume": 100}, index=days) for s in ("AAA", "MOVED")}
    series = pd.DataFrame([{"date": d.strftime("%Y-%m-%d"), "symbol": "MOVED", "series": "BE"} for d in days[-6:-1]])
    c = audit_stock_closes(hist, y, series=series)
    got = [(m["symbol"], m["date"]) for m in c["mismatches"]]
    # AAA's hole has no other-series record; MOVED's last day has none either (record missing): both stay mismatches
    assert got == [("AAA", days[-3].date().isoformat()), ("MOVED", days[-1].date().isoformat())], got
    note = next(n for n in c["notes"] if n.startswith("MOVED"))
    assert "BE series on 5 session(s)" in note and "EQ only" in note
    assert c["other_series_days"] == 5
    without = audit_stock_closes(hist, y)                              # no record at all: every hole is a mismatch
    assert len(without["mismatches"]) == 7


def test_data_audit_run_includes_stock_closes():
    import tempfile
    import data_audit
    days = pd.bdate_range("2026-12-01", periods=25)
    hist = pd.DataFrame([{"date": d.strftime("%Y-%m-%d"), "symbol": "AAA", "close": 10.0, "prev_close": 10.0}
                         for d in days])
    nifty = pd.Series(25000.0, index=days)
    asked = []
    old = data_audit.yahoo_stocks
    data_audit.yahoo_stocks = lambda syms: asked.append(list(syms)) or {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            doc = data_audit.run(Path(tmp) / "a.json", nifty, days, {dt.date(2026, 1, 26): "Republic Day"},
                                 dt.date(2027, 1, 6), yahoo=nifty, hist=hist, actions=[])
    finally:
        data_audit.yahoo_stocks = old
    assert asked == [["AAA"]]
    names = [c["name"] for c in doc["checks"]]
    assert names == ["nifty_close", "sessions", "corporate_actions", "stock_close"]
    assert doc["checks"][-1]["status"] == "unavailable" and doc["status"] == "incomplete"


def test_data_audit_writes_one_file_and_a_log_line():
    import tempfile
    from data_audit import write_audit
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "data_audit.json"
        checks = [{"name": "nifty_close", "status": "ok", "compared": 60, "mismatches": []},
                  {"name": "sessions", "status": "mismatch", "compared": 60,
                   "mismatches": [{"date": "2026-12-10", "kind": "missing_session"}]}]
        doc, line = write_audit(p, checks, as_of="2026-12-24")
        assert json.loads(p.read_text()) == doc
        assert doc["status"] == "mismatch" and doc["as_of"] == "2026-12-24"
        assert "1 mismatch" in line and "sessions" in line
        doc, line = write_audit(p, checks[:1], as_of="2026-12-24")
        assert doc["status"] == "ok" and "all match" in line
        doc, _ = write_audit(p, [{"name": "nifty_close", "status": "unavailable", "mismatches": []}], "2026-12-24")
        assert doc["status"] == "incomplete"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
