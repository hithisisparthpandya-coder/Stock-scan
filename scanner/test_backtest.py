"""Backtester tests: exit mechanics, accounting, no look-ahead, split adjustment, baseline parity.
Run: python scanner/test_backtest.py"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import backtest as bt  # noqa: E402
from demo import make_history, make_long_history  # noqa: E402
from funnel import run_funnel  # noqa: E402
from strategy import build_panel, features, signals  # noqa: E402

CFG = json.loads((Path(__file__).parent / "config.json").read_text())
ZERO = dict(CFG, cost_per_side=0.0, slippage_per_side=0.0, dp_charge=0, bt_warmup=5, bt_capital=100000,
            max_position_pct=1.0, heat_cap=1.0, risk_pct=0.01)


def _panel(bars):
    """bars: list of (open, high, low, close) for one stock 'AAA'."""
    idx = pd.bdate_range("2025-01-01", periods=len(bars))
    a = np.array(bars, float)
    mk = lambda col: pd.DataFrame({"AAA": a[:, col]}, index=idx)
    P = {"O": mk(0), "H": mk(1), "L": mk(2), "C": mk(3)}
    f = {"ll20_prev": P["L"].shift(1).rolling(20, min_periods=1).min(),
         "atr14": pd.DataFrame({"AAA": 2.0}, index=idx),
         "regime": pd.Series("green", index=idx)}
    return P, f


def _run(bars, signal_day=9, stop=95.0, cfg=ZERO, setup="Breakout from base"):
    P, f = _panel(bars)
    orig = bt.signals

    def fake(f_, P_, i, cfg_, strategy, excl):
        if i == signal_day:
            return [{"symbol": "AAA", "close": float(P_["C"].iloc[i, 0]), "stop": stop, "setup": setup}], [], cfg_["risk_pct"]
        return [], [], cfg_["risk_pct"]
    bt.signals = fake
    try:
        return bt.run_backtest(P, f, cfg, "baseline")
    finally:
        bt.signals = orig


FLAT = [(100, 100.5, 99.5, 100)] * 10           # days 0–9, signal on day 9 close = 100


def _swap_run(bbb_open=50.0, bbb_from=20, swap=True):
    """Two stocks. AAA signals on day 9 and then goes nowhere; BBB signals every day from `bbb_from`."""
    T = 40
    idx = pd.bdate_range("2025-01-01", periods=T)
    mk = lambda a, b: pd.DataFrame({"AAA": a, "BBB": b}, index=idx)
    P = {"O": mk([100.0] * T, [bbb_open] * T), "H": mk([100.5] * T, [max(bbb_open, 50.2)] * T),
         "L": mk([99.5] * T, [49.8] * T), "C": mk([100.0] * T, [50.0] * T)}
    f = {"ll20_prev": P["L"].shift(1).rolling(20, min_periods=1).min(), "atr14": mk([2.0] * T, [1.0] * T),
         "regime": pd.Series("green", index=idx)}
    cfg = dict(ZERO, max_positions=1, time_stop_days=100, **({"swap_stale": True} if swap else {}))
    orig = bt.signals

    def fake(f_, P_, i, cfg_, strategy, excl):
        out = []
        if i == 9:
            out.append({"symbol": "AAA", "close": 100.0, "stop": 95.0, "setup": "Breakout from base"})
        if i >= bbb_from:
            out.append({"symbol": "BBB", "close": 50.0, "stop": 47.0, "setup": "Breakout from base"})
        return out, [], cfg_["risk_pct"]
    bt.signals = fake
    try:
        return bt.run_backtest(P, f, cfg, "baseline"), idx
    finally:
        bt.signals = orig


def test_swap_rule_sells_a_stale_holding_for_a_new_signal_only_when_the_buy_fills():
    res, idx = _swap_run()
    t = res.trades.set_index("symbol")
    assert t.loc["AAA", "reason"] == "swap" and t.loc["AAA", "exit_date"] == idx[21].date().isoformat()
    assert t.loc["BBB", "entry_date"] == idx[21].date().isoformat()
    assert res.exposure.max() == 1                              # never more than the slot limit
    early, idx = _swap_run(bbb_from=11)                         # AAA held only 1 day when BBB appears
    a = early.trades.set_index("symbol").loc["AAA"]
    assert a["reason"] == "swap" and a["exit_date"] == idx[16].date().isoformat()   # waits until held 5 days
    gap, _ = _swap_run(bbb_open=52.0)                           # BBB gaps above its limit: keep AAA
    assert list(gap.trades["symbol"]) == ["AAA"] and gap.trades.iloc[0]["reason"] == "end of test"
    off, _ = _swap_run(swap=False)                              # rule off (the live setting): no swap
    assert list(off.trades["symbol"]) == ["AAA"] and "swap_stale" not in CFG


def test_stop_hit_is_minus_1R():
    res = _run(FLAT + [(100, 101, 99, 100), (99, 99.5, 94, 95)])
    t = res.trades.iloc[0]
    assert t["reason"] == "stop" and abs(t["exit"] - 95) < 1e-9 and abs(t["r"] + 1) < 1e-9, t.to_dict()
    assert t["qty"] == 200          # 1% of 1,00,000 = 1,000 / 5 per share


def test_gap_below_stop_fills_at_open():
    res = _run(FLAT + [(100, 101, 99, 100), (90, 91, 88, 89)])
    t = res.trades.iloc[0]
    assert t["reason"] == "stop (gap)" and abs(t["r"] + 2) < 1e-9, t.to_dict()


def test_breakeven_after_1R():
    res = _run(FLAT + [(100, 101, 99, 100), (101, 106, 100.5, 104), (103, 103.5, 99, 100)])
    t = res.trades.iloc[0]
    assert abs(t["r"]) < 1e-9 and "breakeven" in t["reason"], t.to_dict()


def test_partial_at_2R_then_trail():
    bars = FLAT + [(100, 101, 99, 100), (102, 111, 101, 109)] + [(109, 110, 108, 109)] * 3 + \
           [(109, 109, 98, 98.5), (97, 97, 96, 96.5)]
    res = _run(bars)
    t = res.trades.iloc[0]
    # half (100 sh) sold at 110, the rest exits at the next open after a close below the prior 20-day low
    assert t["qty"] == 200 and t["reason"] in ("trail", "breakeven/trail stop"), t.to_dict()
    assert t["pnl"] > 0


def test_drawdown_halt_is_temporary():
    """Regression: the 10% circuit breaker must pause trading, not end it forever."""
    idx = pd.bdate_range("2025-01-01", periods=400)
    # every 3 days: entry at 100, next day gap to 80 → a ~-4R loss each time (forces a deep drawdown)
    o = np.full(400, 100.0); h = np.full(400, 100.5); l = np.full(400, 99.5); c = np.full(400, 100.0)
    for k in range(10, 400, 3):
        o[k] = h[k] = l[k] = c[k] = 80.0
    mk = lambda a: pd.DataFrame({"AAA": a}, index=idx)
    P = {"O": mk(o), "H": mk(h), "L": mk(l), "C": mk(c)}
    f = {"ll20_prev": P["L"].shift(1).rolling(20, min_periods=1).min(),
         "atr14": pd.DataFrame({"AAA": 2.0}, index=idx), "regime": pd.Series("green", index=idx)}
    orig = bt.signals
    bt.signals = lambda f_, P_, i, cfg_, s, e: ([{"symbol": "AAA", "close": 100.0, "stop": 95.0,
                                                  "setup": "x"}], [], cfg_["risk_pct"]) if P_["C"].iloc[i, 0] == 100 else ([], [], cfg_["risk_pct"])
    try:
        res = bt.run_backtest(P, f, ZERO, "adaptive")
    finally:
        bt.signals = orig
    d = pd.to_datetime(res.trades["entry_date"])
    assert len(res.trades) > 5
    assert d.max() > idx[300], "trading never resumed after the drawdown halt"
    gaps = d.diff().dt.days.dropna()
    assert gaps.max() >= 20, "expected a cooling-off pause"


def test_accounting_identity_with_costs():
    hist, nifty = make_long_history(years=3, n_stocks=40)
    P = build_panel(hist); f = features(P, nifty, CFG)
    res = bt.run_backtest(P, f, CFG, "baseline")
    assert abs(res.equity.iloc[-1] - (CFG["bt_capital"] + res.trades["pnl"].sum())) < 1.0


def test_no_lookahead():
    hist, nifty = make_long_history(years=3, n_stocks=40)
    P = build_panel(hist); f = features(P, nifty, CFG)
    a = bt.run_backtest(P, f, CFG, "adaptive")
    cut = P["C"].index[-120]
    h2 = hist.copy()
    later = h2["date"] > cut
    rng = np.random.default_rng(1)
    for col in ("open", "high", "low", "close"):
        h2.loc[later, col] = h2.loc[later, col] * rng.uniform(0.6, 1.6, later.sum())
    h2.loc[later, "prev_close"] = np.nan
    n2 = nifty.copy(); n2[n2.index > cut] *= 0.5
    P2 = build_panel(h2); f2 = features(P2, n2, CFG)
    b = bt.run_backtest(P2, f2, CFG, "adaptive")
    done = lambda r: r.trades[pd.to_datetime(r.trades["exit_date"]) <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(done(a), done(b))
    assert len(done(a)) > 0


def test_split_adjustment():
    hist, _ = make_long_history()
    P = build_panel(hist)
    c = P["C"]["SPLITCO"]
    jumps = (c / c.shift(1) - 1).abs()
    assert jumps.max() < 0.2, f"split not adjusted: max daily move {jumps.max():.2%}"
    raw = hist[hist.symbol == "SPLITCO"].set_index("date")["close"]
    assert (raw / raw.shift(1) - 1).abs().max() > 0.4      # raw data really does contain the split


def test_baseline_matches_live_funnel():
    hist, nifty, excluded, names = make_history()
    live = run_funnel(hist, CFG, excluded, names)["candidates"]
    P = build_panel(hist); f = features(P, nifty, CFG)
    assert bool(f["market_ok"].iloc[-1])
    cands, _, _ = signals(f, P, len(P["C"]) - 1, CFG, "baseline", excluded)
    assert [c["symbol"] for c in cands] == [c["symbol"] for c in live]
    for x, y in zip(cands, live):
        assert abs(x["stop"] - y["stop"]) < 0.01


def test_report_runs_on_demo():
    import bt_report
    hist, nifty = make_long_history(years=3, n_stocks=40)
    rep = bt_report.run(hist, nifty, CFG, demo=True)
    assert set(rep["strategies"]) == {"baseline", "adaptive"}
    assert rep["verdict"]["recommended"] in ("baseline", "adaptive", "none")
    json.dumps(rep, default=str)




def test_paper_ledger_matches_backtest():
    """The live ledger, stepped one day at a time, must make exactly the trades the backtest makes."""
    import tempfile
    import ledger
    hist, nifty = make_long_history(years=2.2, n_stocks=40)
    hist = hist[hist.symbol != "SPLITCO"]
    P = build_panel(hist); f = features(P, nifty, CFG)
    dates = P["C"].index
    s0 = len(dates) - 140
    cfg = dict(CFG, capital=CFG["bt_capital"])
    for strategy in ("baseline", "adaptive"):
        path = Path(tempfile.mkdtemp()) / "ledger.json"
        for i in range(s0, len(dates)):
            d = dates[i]
            cands, _, _ = signals(f, P, i, cfg, strategy, set())
            picks = [{"symbol": c["symbol"], "stop": c["stop"], "setup": c["setup"], "entry": c["close"]} for c in cands]
            fd = {k: (v.loc[:d] if hasattr(v, "loc") else v) for k, v in f.items()}
            led = ledger.update(path, hist[hist.date <= d], fd, picks, cfg, strategy)
        res = bt.run_backtest(P, f, dict(cfg, bt_warmup=0), strategy, start=dates[s0])
        bt_tr = res.trades[res.trades.reason != "end of test"].reset_index(drop=True)
        led_tr = pd.DataFrame(led["sim"]["trades"])
        cols = ["symbol", "entry_date", "exit_date", "qty", "pnl", "reason"]
        assert len(bt_tr) > 3, strategy
        pd.testing.assert_frame_equal(bt_tr[cols], led_tr[cols], check_dtype=False)


def test_momentum_portfolio_accounting_and_schedule():
    hist, nifty = make_long_history(years=3, n_stocks=40)
    P = build_panel(hist); f = features(P, nifty, CFG)
    res = bt.run_momentum_portfolio(P, f, CFG, n_hold=10, universe=30)
    t = res.trades
    assert len(t) > 10
    assert abs(res.equity.iloc[-1] - (CFG["bt_capital"] + t["pnl"].sum())) < 1.0
    assert res.exposure.max() <= 10
    dates = P["C"].index
    first_of_month = {d for k, d in enumerate(dates[1:], 1) if d.month != dates[k - 1].month}
    assert set(pd.to_datetime(t["entry_date"])) <= first_of_month, "buys must happen only at a month's first open"


def test_momentum_portfolio_no_lookahead():
    hist, nifty = make_long_history(years=3, n_stocks=40)
    P = build_panel(hist); f = features(P, nifty, CFG)
    a = bt.run_momentum_portfolio(P, f, CFG, n_hold=10, universe=30)
    cut = P["C"].index[-120]
    h2 = hist.copy()
    later = h2["date"] > cut
    rng = np.random.default_rng(2)
    for col in ("open", "high", "low", "close"):
        h2.loc[later, col] = h2.loc[later, col] * rng.uniform(0.6, 1.6, later.sum())
    h2.loc[later, "prev_close"] = np.nan
    P2 = build_panel(h2); f2 = features(P2, nifty, CFG)
    b = bt.run_momentum_portfolio(P2, f2, CFG, n_hold=10, universe=30)
    done = lambda r: r.trades[pd.to_datetime(r.trades["exit_date"]) <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(done(a), done(b))
    assert len(done(a)) > 0
    pd.testing.assert_series_equal(a.equity[a.equity.index <= cut], b.equity[b.equity.index <= cut])


def test_momentum_market_filter_goes_to_cash():
    hist, nifty = make_long_history(years=3, n_stocks=40)
    P = build_panel(hist); f = features(P, nifty, CFG)
    dates = P["C"].index
    k = int(len(dates) * 0.6)
    f2 = dict(f)
    nf = f["nifty"].copy()
    nf.iloc[k:] = f["nifty200"].iloc[k:] * 0.9                # Nifty below its 200-DMA from day k
    f2["nifty"] = nf
    res = bt.run_momentum_portfolio(P, f2, CFG, n_hold=10, universe=30, market_filter=True)
    t = res.trades
    assert abs(res.equity.iloc[-1] - (CFG["bt_capital"] + t["pnl"].sum())) < 1.0
    later = res.exposure[res.exposure.index >= dates[k + 25]]
    assert len(later) and later.max() == 0, "must hold no stocks once the filter is off"
    assert res.exposure[res.exposure.index < dates[k]].max() > 0
    assert (t["reason"] == "market filter").any()
    paid = bt.run_momentum_portfolio(P, f2, CFG, n_hold=10, universe=30, market_filter=True, cash_yield=0.06)
    gain = paid.equity.iloc[-1] - res.equity.iloc[-1]
    assert gain > 0
    # filter off → identical to the plain portfolio
    a = bt.run_momentum_portfolio(P, f, CFG, n_hold=10, universe=30)
    b = bt.run_momentum_portfolio(P, f, CFG, n_hold=10, universe=30, market_filter=False, cash_yield=0.06)
    pd.testing.assert_series_equal(a.equity, b.equity)


def test_factor_study_matches_signals_and_runs():
    """The vectorised funnel used by the factor study must select the same stocks as strategy.signals."""
    import bt_factors
    hist, nifty = make_long_history(years=3, n_stocks=40)
    P = build_panel(hist); f = features(P, nifty, CFG)
    m, _, _, _ = bt_factors.baseline_mask_and_score(P, f, CFG)
    for i in range(300, len(P["C"]), 23):
        cands, _, _ = signals(f, P, i, CFG, "baseline", set())
        assert set(c["symbol"] for c in cands) == set(m.columns[m.iloc[i].values]), i
    out = bt_factors.factor_study(P, f, CFG, P["C"].index[int(len(P["C"]) * 0.55)], 260)
    assert len(out["rankings"]) == 8 and out["summary"]
    json.dumps(out)


def test_report_has_research_section():
    import bt_report
    hist, nifty = make_long_history(years=3, n_stocks=40)
    rep = bt_report.run(hist, nifty, CFG, demo=True)
    r = rep["research_all"][1]
    assert r["id"] == "a2_momentum_market_filter" and len(rep["research_all"]) == 6
    assert "time_in_market_pct" in r["out_of_sample"]["strategy"] and r["idle_cash_variant"]["all"]
    b = rep["research_all"][2]
    assert b["id"] == "b_breakout_only" and set(b["variants"]) == {"baseline", "adaptive"}
    c = rep["research_all"][3]
    assert c["id"] == "c_wide_trail_sma50" and set(c["variants"]) == {"baseline", "adaptive"}
    assert "cagr_pct" in c["variants"]["baseline"]["out_of_sample"]["nifty"]
    assert "cagr_pct" in b["variants"]["adaptive"]["out_of_sample"]["nifty"]
    assert r["in_sample"]["strategy"]["cagr_pct"] is not None and "cagr_pct" in r["out_of_sample"]["nifty"]
    e = rep["research"]
    assert e["id"] == "e_slots_and_swap" and set(e["variants"]) == {"current", "five_slots", "swap"}
    assert all("cagr_pct" in v["out_of_sample"]["strategy"] for v in e["variants"].values())
    assert e["variants"]["swap"]["swaps"] >= 0 and e["variants"]["current"]["swaps"] == 0
    d = rep["research_all"][4]
    assert d["id"] == "d_order_block" and set(d["variants"]) == {"orderblock"}
    assert "cagr_pct" in d["variants"]["orderblock"]["out_of_sample"]["nifty"] and "zone_hold" in d
    lib = rep.pop("_library")
    assert lib and lib["n_strategies"] >= 25 and lib["selector"]["current"]["latest"]
    assert {r["market"] for r in lib["strategies"]} >= {"Indian stocks – swing", "Indian stocks – rules",
                                                         "Indian stocks – monthly", "Global assets (INR)", "Crypto", "Mutual funds"}
    stock_ids = {r["id"] for r in lib["strategies"] if r["market"] in ("Indian stocks – rules", "Indian stocks – monthly")}
    ch = lib["current_holdings"]
    assert set(ch) == stock_ids, set(ch) ^ stock_ids
    syms = set(hist["symbol"])
    for sid, x in ch.items():
        assert x["kind"] in ("rules", "monthly") and x["as_of"]
        assert {s["symbol"] for s in x["hold"]} <= syms
        assert len(x["hold"]) <= (5 if x["kind"] == "rules" else 15)
    assert any(x["hold"] for x in ch.values())
    json.dumps(lib, default=str)
    s = json.dumps(rep, default=str)
    assert "NaN" not in s


# ---------------------------------------------------------------- research d: order blocks
OB_BARS = [(100, 101, 99, 100)] * 6 + [
    (100, 104, 99.5, 103),      # 6  swing high 104 (known on day 8)
    (103, 103.5, 101, 101.5),   # 7
    (101.5, 102, 100, 100.5),   # 8
    (100.5, 101, 98, 98.5),     # 9  last red candle → zone 98–101
    (99, 103, 98.8, 102.8),     # 10
    (103, 108, 102.9, 107.5),   # 11 closes above 104 with a fair-value gap → zone born
    (107.5, 109, 106, 108.5),   # 12
    (108, 108.5, 104, 105),     # 13
    (105, 105.5, 100.5, 101.5), # 14 first return into the zone, closes inside → signal
    (101.5, 104, 101, 103.5),   # 15
    (103.5, 104, 99.5, 100),    # 16 second touch – no new signal
]


def _ob(bars):
    import orderblock
    P, f = _panel(bars)
    return orderblock.compute(P, f, CFG)


def test_order_block_first_retest_signal():
    ob = _ob(OB_BARS)
    days = list(np.nonzero(ob["ob_sig"]["AAA"].values)[0])
    assert days == [14], days
    assert ob["ob_top"]["AAA"].iloc[14] == 101 and ob["ob_bot"]["AAA"].iloc[14] == 98
    assert ob["ob_tgt"]["AAA"].iloc[14] == 109          # highest high since the break, before the retest
    z = ob["zones"]["AAA"]["bull"]
    assert z["status"] == "retested" and z["top"] == 101 and z["bot"] == 98


def test_order_block_no_lookahead():
    full = _ob(OB_BARS)["ob_sig"]["AAA"].values
    for n in range(8, len(OB_BARS) + 1):
        part = _ob(OB_BARS[:n])["ob_sig"]["AAA"].values
        assert (part == full[:n]).all(), n


def test_order_block_close_below_zone_kills_it():
    bars = OB_BARS[:14] + [(105, 105.5, 96, 97)]        # dives through the zone and closes below it
    ob = _ob(bars)
    assert not ob["ob_sig"]["AAA"].values.any()
    assert ob["zones"]["AAA"]["bull"]["status"] == "broken"


def test_order_block_needs_displacement():
    import orderblock
    # creeps over 104: no fair-value gap in the 3 bars, and the close is less than 1 ATR (5) above the zone
    slow = OB_BARS[:10] + [(99, 101.5, 98.8, 101.2), (101.2, 104.6, 101, 104.5), (104.5, 105, 103, 104),
                           (104, 104.2, 102, 102.5), (102.5, 102.6, 100.5, 101.5)]
    P, f = _panel(slow)
    f["atr14"] = f["atr14"] * 0 + 5
    assert not orderblock.compute(P, f, CFG)["ob_sig"]["AAA"].values.any()
    f["atr14"] = f["atr14"] * 0 + 2       # same bars with a 2-point ATR: the close is 3.5 above the zone → counts
    assert orderblock.compute(P, f, CFG)["ob_sig"]["AAA"].values.any()


def test_strength_and_levels():
    import orderblock as ob
    assert float(ob.strength(100, 105, 99, 104, 4)) == 1.0          # one-sided up day
    assert float(ob.strength(100, 103, 98, 102, 4)) == 0.0          # went both ways
    assert float(ob.strength(100, 101, 94, 95, 5)) == -1.0          # one-sided down day
    lv = ob.zone_levels({"top": 101, "bot": 98, "ext": 109, "status": "fresh", "born": "x"}, "bull", 104)
    assert lv["where"] == "above zone" and lv["rr"] == 2.7
    rows = [{"symbol": f"S{i}", "industry": "Banks" if i < 4 else "IT", "last": 100, "pchange": 1,
             "strength": 1 - i / 10, "zones": {}} for i in range(6)]
    b = ob.board(rows, top=20, per_sector=2)
    assert [r["symbol"] for r in b["bullish"]] == ["S0", "S1", "S4", "S5"] and b["bearish"] == []


def test_orderblock_strategy_signals_flow_into_backtest():
    import orderblock
    P, f = _panel(OB_BARS + [(102, 106, 101.8, 105.5)] * 3)
    ob = orderblock.compute(P, f, CFG)
    idx = P["C"].index
    f.update({k: v for k, v in ob.items() if k != "zones"})
    f.update({"market_ok": pd.Series(True, index=idx), "sma50": P["C"] * 0 + 90, "sma200": P["C"] * 0 + 80,
              "sma200_prev": P["C"] * 0 + 79, "ema20": P["C"], "avgvol20": P["C"] * 0 + 1, "avgturn20": P["C"] * 0 + 100,
              "hh20": P["H"], "low3": P["L"], "low10": P["L"], "days": P["C"] * 0 + 500, "ret63": P["C"] * 0,
              "mom_pct": P["C"] * 0 + 0.5})
    P["V"] = P["C"] * 0 + 1
    cands, counts, risk = signals(f, P, 14, CFG, "orderblock", set())
    assert [c["symbol"] for c in cands] == ["AAA"] and abs(cands[0]["stop"] - 98 * 0.995) < 1e-9
    assert risk == CFG["risk_pct"] and cands[0]["setup"] == "Order block retest"
    assert signals(f, P, 13, CFG, "orderblock", set())[0] == []


def test_orderblock_paper_ledger_queues_and_fills(tmp=None):
    import tempfile
    import ledger
    assert ledger._risk_for("orderblock", "amber", True, CFG) == CFG["risk_pct"]
    assert ledger._risk_for("orderblock", "green", False, CFG) == 0.0     # Nifty below its 50 DMA → no new orders
    bars = OB_BARS + [(102, 106, 101.8, 105.5)] * 3
    idx = pd.bdate_range("2025-01-01", periods=len(bars))
    a = np.array(bars, float)
    hist = pd.DataFrame({"date": np.repeat(idx, 1), "symbol": "AAA", "open": a[:, 0], "high": a[:, 1],
                         "low": a[:, 2], "close": a[:, 3]})
    feat = {"regime": pd.Series("amber", index=idx), "market_ok": pd.Series(True, index=idx),
            "atr14": pd.DataFrame({"AAA": 2.0}, index=idx)}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ledger_orderblock.json"
        cut = hist[hist["date"] <= idx[14]]
        led = ledger.update(path, cut, feat, [{"symbol": "AAA", "stop": 97.51, "entry": 101.5, "setup": "Order block retest"}],
                            CFG, "orderblock")
        assert led["queued"] and led["queued"][0]["symbol"] == "AAA" and led["strategy"] == "orderblock"
        led = ledger.update(path, hist[hist["date"] <= idx[15]], feat, [], CFG, "orderblock")
        assert [p["symbol"] for p in led["open_positions"]] == ["AAA"] and led["open_positions"][0]["entry"] == 101.5


# ---------------------------------------------------------------- strategy library + selector
def test_selector_uses_only_past_data_and_prefers_steady_winner():
    import library
    idx = pd.date_range("2015-01-31", periods=80, freq="ME")
    rng = np.random.default_rng(1)
    good = 100 * np.cumprod(1 + 0.015 + rng.normal(0, 0.01, 80))
    bad = 100 * np.cumprod(1 - 0.005 + rng.normal(0, 0.03, 80))
    M = pd.DataFrame({"good": good, "bad": bad, "late": np.r_[[np.nan] * 40, 100 * np.cumprod(1 + rng.normal(0.01, 0.02, 40))]}, index=idx)
    eq, log = library.walk_forward(M, set())
    assert log[30]["chosen"][0] == "good" and "late" not in log[30]["chosen"]
    M2 = M.copy()
    M2.iloc[50:] = M2.iloc[50:] * 3            # change the future: choices up to month 49 must not move
    _, log2 = library.walk_forward(M2, set())
    assert [x["chosen"] for x in log[:50]] == [x["chosen"] for x in log2[:50]]
    assert log[-1]["latest"] and len(eq) == len(M) - 1


def test_selector_caps_crypto_and_holds_cash_when_nothing_beats_it():
    import library
    idx = pd.date_range("2015-01-31", periods=40, freq="ME")
    up = lambda g: 100 * (1 + g) ** np.arange(40)
    M = pd.DataFrame({"c1": up(0.05), "c2": up(0.04), "s1": up(0.01) * (1 + 0.001 * np.sin(np.arange(40)))}, index=idx)
    _, log = library.walk_forward(M, {"c1", "c2"})
    assert sum(c in ("c1", "c2") for c in log[-1]["chosen"]) <= 1
    flat = pd.DataFrame({"x": 100 * (1 + 0.001 * np.sin(np.arange(40)))}, index=idx)
    eq, log = library.walk_forward(flat, set())
    assert log[-1]["chosen"] == [] and eq.iloc[-1] > 100       # all cash, earning the cash rate


def test_after_tax_curve_taxes_each_years_gain_and_carries_losses_forward():
    import library
    idx = pd.to_datetime(["2020-12-31", "2021-12-31", "2022-12-31", "2023-12-31"])
    e = pd.Series([100.0, 110.0, 99.0, 121.0], index=idx)      # +10, -10%, +22.2%
    a = library.after_tax(e, rate=0.2)
    assert abs(a.iloc[1] - 108.0) < 1e-9                         # 10 gain → 2 tax
    assert abs(a.iloc[2] - 108.0 * 0.9) < 1e-9                   # loss year: no tax, 10.8 loss carried forward
    g = 97.2 * (121 / 99 - 1)                                    # 2023 gain on the after-tax balance
    assert abs(a.iloc[3] - (97.2 + g - 0.2 * max(0, g - 10.8))) < 1e-9
    m = pd.Series(100 * 1.01 ** np.arange(25), index=pd.date_range("2021-01-31", periods=25, freq="ME"))
    am = library.after_tax(m, rate=0.2)
    assert am.iloc[-1] < m.iloc[-1] and np.allclose(am.iloc[:11], m.iloc[:11])   # taxed only at the year end


def test_selector_checks_are_reported_but_settings_unchanged():
    import library
    hist, nifty = make_long_history(years=3, n_stocks=40)
    import bt_report
    rep = bt_report.run(hist, nifty, CFG, demo=True)
    lib = rep.pop("_library")
    s = lib["selector"]["sensitivity"]
    assert {"lookback_12m", "lookback_24m", "lookback_60m", "switch_cost_1pct", "top_2", "top_5", "after_tax"} <= set(s)
    assert all(x["label"] for x in s.values())
    assert lib["selector"]["settings"] == library.SEL == {"lookback": 36, "min_hist": 24, "top": 3, "switch_cost": 0.005, "max_crypto": 1}
    so, at = lib["selector"]["all"], s["after_tax"]["all"]
    assert at["cagr_pct"] <= so["cagr_pct"]


def test_signal_portfolio_accounting():
    import library
    P, _ = _panel([(100, 101, 99, 100)] * 5 + [(110, 111, 109, 110)] * 3)
    T = len(P["C"])
    entry = np.zeros((T, 1), bool); entry[2, 0] = True
    exit_ = np.zeros((T, 1), bool); exit_[5, 0] = True
    cfg = dict(ZERO, bt_capital=10000)
    e = library.run_signal_portfolio(P, cfg, entry, exit_, np.zeros((T, 1)), np.ones((T, 1), bool), 0, k=1)
    # bought 100 shares at day-3 open (100), sold at day-6 open (110): +1,000, no costs
    assert abs(e.iloc[-1] - 11000) < 1e-6, e.tolist()


def test_signal_portfolio_reports_open_positions_and_next_open_orders():
    import library
    P, _ = _panel([(100, 101, 99, 100)] * 5 + [(110, 111, 109, 110)] * 3)
    T = len(P["C"])
    cfg = dict(ZERO, bt_capital=10000)
    entry = np.zeros((T, 1), bool); entry[2, 0] = True
    st = {}
    library.run_signal_portfolio(P, cfg, entry, np.zeros((T, 1), bool), np.zeros((T, 1)), np.ones((T, 1), bool), 0, k=1, state=st)
    assert st["holding"] == [{"j": 0, "entry_i": 3, "entry": 100.0, "last": 110.0}] and st["buy"] == [] and st["sell"] == []
    exit_ = np.zeros((T, 1), bool); exit_[T - 1, 0] = True       # exit fires on the last close → sell at the next open
    st = {}
    library.run_signal_portfolio(P, cfg, entry, exit_, np.zeros((T, 1)), np.ones((T, 1), bool), 0, k=1, state=st)
    assert st["sell"] == [0] and len(st["holding"]) == 1
    entry2 = np.zeros((T, 1), bool); entry2[T - 1, 0] = True     # entry fires on the last close → buy at the next open
    st = {}
    e = library.run_signal_portfolio(P, cfg, entry2, np.zeros((T, 1), bool), np.zeros((T, 1)), np.ones((T, 1), bool), 0, k=1, state=st)
    assert st["holding"] == [] and st["buy"] == [0] and abs(e.iloc[-1] - 10000) < 1e-9
    h = library.rule_holdings(P, st, 1)
    assert h["kind"] == "rules" and h["buy_next_open"] == ["AAA"] and h["hold"] == [] and h["as_of"] == P["C"].index[-1].date().isoformat()


def test_monthly_holdings_use_the_last_month_end_list_and_no_future_data():
    import library
    from strategy import momentum_ranking
    hist, nifty = make_long_history(years=3, n_stocks=40)
    P = build_panel(hist); f = features(P, nifty, CFG)
    dates = P["C"].index
    h = library.monthly_holdings(P, f, CFG, momentum_ranking, n_hold=10, universe=30)
    ends = [k for k in range(len(dates) - 1) if dates[k + 1].month != dates[k].month]
    pk = ends[-1]
    assert h["kind"] == "monthly" and h["picked_on"] == dates[pk].date().isoformat() and h["as_of"] == dates[-1].date().isoformat()
    r = momentum_ranking(f, P, pk, CFG, 30)
    want = list(r[r["close"] <= CFG["bt_capital"] / 10 * 0.95].index[:10])
    assert [x["symbol"] for x in h["hold"]] == want and len(want) == 10 and not h["cash"]
    assert len(h["today"]) == 10 and all(x["close"] > 0 for x in h["today"])
    # change prices after the month end: the held list must not move
    h2 = hist.copy()
    later = h2["date"] > dates[pk]
    h2.loc[later, ["open", "high", "low", "close"]] *= 1.7
    h2.loc[later, "prev_close"] = np.nan
    P2 = build_panel(h2); f2 = features(P2, nifty, CFG)
    assert [x["symbol"] for x in library.monthly_holdings(P2, f2, CFG, momentum_ranking, n_hold=10, universe=30)["hold"]] == want
    # market filter off → cash, no list
    f3 = dict(f); nf = f["nifty"].copy(); nf.iloc[-60:] = f["nifty200"].iloc[-60:] * 0.9; f3["nifty"] = nf
    h3 = library.monthly_holdings(P, f3, CFG, momentum_ranking, market_filter=True, n_hold=10, universe=30)
    assert h3["cash"] and h3["hold"] == [] and h3["cash_today"] and h3["today"] == []


def test_allocation_rules_on_demo_assets():
    import library
    from global_assets import demo_assets
    A = demo_assets(years=6)
    for sid, (_, _, _, fn) in library.allocation_rules().items():
        e = library.run_allocation(A, fn)
        assert e.notna().all() and (e > 0).all(), sid
    btc = library.run_allocation(A, library.allocation_rules()["bh_btc"][3])
    assert btc.index[0] > A["BTC"].first_valid_index()          # no cash-filled years before Bitcoin existed
    M = library._monthly(A)
    w = library.allocation_rules()["all_weather"][3](M, len(M) - 1)
    assert abs(sum(w.values()) - 1) < 1e-9 and w["USBOND"] > w["NIFTY"]     # calmer asset gets more weight


def _flat_assets(start, end, **moves):
    """Weekday NIFTY that gains 0.01% a day (so every day is a trading day) plus cash; `moves` = {"YYYY_MM_DD": return}."""
    from global_assets import cash_series
    idx = pd.bdate_range(start, end)
    r = pd.Series(0.0001, index=idx)
    for d, x in moves.items():
        r[pd.Timestamp(d.strip("d").replace("_", "-"))] = x
    return pd.DataFrame({"NIFTY": 100 * (1 + r).cumprod(), "CASH": cash_series(idx)})


def test_sell_in_may_holds_nifty_for_november_to_april_only():
    import library
    A = _flat_assets("2023-01-02", "2025-01-31")
    label, source, market, fn = library.allocation_rules()["sell_in_may"]
    M = library._monthly(A)
    for t in range(1, len(M)):
        nxt = (M.index[t] + pd.offsets.MonthEnd(1)).month           # the weight chosen at month end t earns the next month
        assert fn(M.iloc[: t + 1], t) == ({"NIFTY": 1.0} if nxt in (11, 12, 1, 2, 3, 4) else {"CASH": 1.0}), M.index[t]
    assert "Bouman" in source


def test_turn_of_month_holds_the_last_4_and_first_3_trading_days():
    import library
    A = _flat_assets("2024-01-01", "2024-06-14")
    hold = library.turn_of_month_days(A["NIFTY"])
    got = [d.date().isoformat() for d in hold.index[hold] if d.month in (3, 4) and not (d.month == 3 and d.day < 10)]
    # March 2024 ends on Friday 29th; April on Tuesday 30th
    assert got == ["2024-03-26", "2024-03-27", "2024-03-28", "2024-03-29", "2024-04-01", "2024-04-02", "2024-04-03",
                   "2024-04-25", "2024-04-26", "2024-04-29", "2024-04-30"]
    # a holiday (unchanged, carried-forward close) is not a trading day: the window starts one session earlier
    B = A["NIFTY"].copy()
    B["2024-03-29"] = B["2024-03-28"]
    h2 = library.turn_of_month_days(B)
    assert h2["2024-03-25"] and pd.Timestamp("2024-03-29") not in h2.index and not h2["2024-03-22"]


def test_turn_of_month_never_uses_later_prices():
    import library
    A = _flat_assets("2024-01-01", "2024-08-30")
    full = library.turn_of_month_days(A["NIFTY"])
    for cut in ("2024-06-12", "2024-06-25", "2024-06-26", "2024-06-28", "2024-07-02"):
        part = library.turn_of_month_days(A["NIFTY"][:cut])         # mid-month: the month's end is counted in weekdays
        assert part.equals(full[:cut]), cut


def test_turn_of_month_earns_only_its_window_and_pays_for_each_switch():
    import library
    base = _flat_assets("2024-01-01", "2024-06-28")
    inside = _flat_assets("2024-01-01", "2024-06-28", d2024_04_02=0.05)
    outside = _flat_assets("2024-01-01", "2024-06-28", d2024_04_15=0.05)
    e0, w0 = library.run_turn_of_month(base, cost=0.0)
    e1, _ = library.run_turn_of_month(inside, cost=0.0)
    e2, _ = library.run_turn_of_month(outside, cost=0.0)
    assert abs(e1.iloc[-1] / e0.iloc[-1] - 1.05 / 1.0001) < 1e-9 and abs(e2.iloc[-1] / e0.iloc[-1] - 1) < 1e-9
    ec, _ = library.run_turn_of_month(base, cost=0.002)
    apr = lambda e: e["2024-04-30"] / e["2024-03-31"]
    # April: out after the 3rd session, back in for the last 4 = 2 switches of a full swap (turnover 2 each)
    assert abs(apr(ec) / apr(e0) - (1 - 0.002 * 2) ** 2) < 1e-9
    assert w0 == {"NIFTY": 1.0}                                     # next session is 1 July, the month's first
    assert library.run_turn_of_month(base[:"2024-06-12"])[1] == {"CASH": 1.0}
    assert library.run_turn_of_month(base[:"2024-06-24"])[1] == {"NIFTY": 1.0}      # 25 June = 4th-last session


def test_calendar_strategies_are_in_the_library_report():
    hist, nifty = make_long_history(years=3, n_stocks=40)
    import bt_report
    lib = bt_report.run(hist, nifty, CFG, demo=True).pop("_library")
    rows = {r["id"]: r for r in lib["strategies"]}
    for sid in ("sell_in_may", "turn_of_month"):
        assert rows[sid]["all"]["months"] > 24 and rows[sid]["source"] and rows[sid]["market"] == "Global assets (INR)"
        assert set(lib["current_allocations"][sid]) <= {"NIFTY", "CASH"}


def _tom_ledger(A, days, led=None, lib=None):
    """Evening runs on each of `days` with turn of the month chosen for November 2026 (other two slots in cash)."""
    import selector_ledger as sl
    led, seen = led or {}, {}
    for d in days:
        led = sl.step(led, lib or _sel_lib("2026-11-30", ["turn_of_month"]), A, _ts(f"{d:%Y-%m-%d} 14:00"), 35000)
        if led["slots"]:
            seen[led["last_date"]] = led["slots"][0]
    return led, seen


def test_selector_ledger_follows_turn_of_month_day_by_day():
    A = _sel_assets()
    led, seen = _tom_ledger(A, pd.bdate_range("2026-12-08", "2027-01-12"))
    assert not led["slots"][0].get("untracked")
    held = [d for d, s in seen.items() if s["weights"] == {"NIFTY": 1.0}]
    # bought at the close before the window (4th-last session = Mon 28 Dec), sold at the close of January's 3rd session
    assert held == ["2026-12-25", "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31", "2027-01-01", "2027-01-04"]
    assert all(s["weights"] in ({"NIFTY": 1.0}, {"CASH": 1.0}) and list(s["hold"]) == list(s["weights"]) for s in seen.values())


def test_selector_ledger_turn_of_month_earns_what_the_backtest_earns():
    import library
    A = _sel_assets()
    _, seen = _tom_ledger(A, pd.bdate_range("2026-12-08", "2027-02-02"))
    back, _ = library.run_turn_of_month(A[:"2027-01-29"])
    got = seen["2027-01-29"]["value"] / seen["2026-12-31"]["value"]
    assert abs(got / (back.iloc[-1] / back.iloc[-2]) - 1) < 1e-6           # same days held, same cost per switch


def test_selector_ledger_turn_of_month_runs_do_not_depend_on_how_often_it_runs():
    A = _sel_assets()
    days = pd.bdate_range("2026-12-08", "2027-01-12")
    daily, seen = _tom_ledger(A, days)
    assert any(s["weights"] == {"NIFTY": 1.0} for s in seen.values())
    gaps, _ = _tom_ledger(A, [days[0], days[4], days[-1]])              # scans missed over the window
    assert abs(daily["equity"] - gaps["equity"]) < .05 and daily["slots"][0]["weights"] == gaps["slots"][0]["weights"]


def test_selector_ledger_turn_of_month_never_trades_on_an_exchange_holiday():
    A = _sel_assets()
    A.loc["2026-12-25", "NIFTY"] = A.at[pd.Timestamp("2026-12-24"), "NIFTY"]       # Christmas: the close is carried forward
    _, seen = _tom_ledger(A, pd.bdate_range("2026-12-08", "2027-01-12"))
    assert seen["2026-12-25"]["weights"] == {"CASH": 1.0} and seen["2026-12-28"]["weights"] == {"NIFTY": 1.0}


def test_selector_ledger_turn_of_month_position_survives_a_re_pick():
    A, dec = _sel_assets(), _sel_lib("2026-12-31", ["turn_of_month"])
    led, _ = _tom_ledger(A, pd.bdate_range("2026-12-08", "2026-12-31"))
    assert led["slots"][0]["weights"] == {"NIFTY": 1.0}
    kept, _ = _tom_ledger(A, pd.bdate_range("2027-01-01", "2027-01-05"), led)          # the same days without a re-pick
    led, _ = _tom_ledger(A, pd.bdate_range("2027-01-01", "2027-01-05"), led, dec)      # re-picked at the 4 Jan close
    assert led["month"] == "2026-12-31" and led["last_date"] == "2027-01-04"
    assert led["slots"][0]["weights"] == {"NIFTY": 1.0}
    assert abs(led["equity"] - kept["equity"]) < .02                                   # no sell-and-rebuy cost
    led, _ = _tom_ledger(A, pd.bdate_range("2027-01-06", "2027-01-06"), led, dec)
    assert led["slots"][0]["weights"] == {"CASH": 1.0}                                 # and the window still closes on time


def test_jsonsafe_never_writes_nan():
    import jsonsafe
    out = json.loads(jsonsafe.dumps({"a": float("nan"), "b": [np.float64("inf"), 1.5], "c": np.int64(3), "d": "NaN text"}))
    assert out == {"a": None, "b": [None, 1.5], "c": 3, "d": "NaN text"}


def _hist(rows):
    return pd.DataFrame(rows, columns=["date", "symbol", "open", "high", "low", "close", "prev_close"])


def test_ledger_survives_a_held_stock_with_no_bar_and_demo_never_touches_real():
    import tempfile
    import ledger
    idx = pd.bdate_range("2025-01-01", periods=25)
    rows = [(d, "AAA", 100, 101, 99, 100, 100) for d in idx] + [(d, "BBB", 50, 51, 49, 50, 50) for d in idx]
    feat = {"regime": pd.Series("amber", index=idx), "market_ok": pd.Series(True, index=idx),
            "atr14": pd.DataFrame({"AAA": 2.0, "BBB": 1.0}, index=idx)}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ledger.json"
        h = _hist(rows)
        ledger.update(path, h[h["date"] <= idx[20]], feat, [{"symbol": "AAA", "stop": 95, "entry": 100, "setup": "x"}], CFG, "baseline")
        ledger.update(path, h[h["date"] <= idx[21]], feat, [], CFG, "baseline")          # bought at the open
        no_bar = h[~((h["symbol"] == "AAA") & (h["date"] == idx[22]))]                     # AAA suspended today
        led = ledger.update(path, no_bar[no_bar["date"] <= idx[22]], feat, [], CFG, "baseline")
        txt = path.read_text()
        assert "NaN" not in txt and led["open_positions"][0]["last"] == 100.0
        before = path.read_text()
        ledger.update(path, h, feat, [], CFG, "baseline", demo=True)                     # local demo run
        assert path.read_text() == before


def test_split_detection_ignores_a_missing_trading_day():
    from strategy import adjustment_multiplier
    idx = pd.bdate_range("2025-01-01", periods=4)
    cols = [f"S{i}" for i in range(60)]
    C = pd.DataFrame(100.0, index=idx, columns=cols)
    C.iloc[2:] = 110.0                                   # everyone up 10% across a missing day…
    PC = C.shift(1)
    PC.iloc[2] = 105.0                                   # …so NSE's prev close (the missing day) ≠ our last close
    assert (adjustment_multiplier(C, PC) == 1.0).all().all()
    C2 = C.copy(); C2.iloc[2:, 0] = 55.0                # one genuine 1:2 split (110 → 55)…
    PC2 = C2.shift(1); PC2.iloc[2, 0] = 50.0            # …NSE's adjusted prev close is half of 100
    M = adjustment_multiplier(C2, PC2)
    assert abs(M.iloc[0, 0] - 0.5) < 1e-9 and (M.iloc[:, 1:] == 1.0).all().all()


def test_paper_trail_uses_split_adjusted_lows():
    import tempfile
    import ledger
    idx = pd.bdate_range("2025-01-01", periods=30)
    rows = []
    for k, d in enumerate(idx):
        if k < 25:
            px = 100 + k                               # rising: the trade gets past +1R and the trail turns on
            rows.append((d, "AAA", px, px + 1, px - 1, px, px - 1))
        else:                                          # 1:1 bonus on day 25: prices halve, prev close adjusted
            px = (100 + k) / 2
            rows.append((d, "AAA", px, px + 0.5, px - 0.5, px, px - 0.5 if k > 25 else (100 + k - 1) / 2))
    feat = {"regime": pd.Series("amber", index=idx), "market_ok": pd.Series(True, index=idx),
            "atr14": pd.DataFrame({"AAA": 2.0}, index=idx)}
    h = _hist(rows)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "l.json"
        ledger.update(path, h[h["date"] <= idx[10]], feat, [{"symbol": "AAA", "stop": 105, "entry": 110, "setup": "x"}], CFG, "baseline")
        led = ledger.update(path, h, feat, [], CFG, "baseline")
        assert [p["symbol"] for p in led["open_positions"]] == ["AAA"], led["recent_trades"]   # not sold by the bonus


# ---------------------------------------------------------------- selector paper ledger
def _sel_assets(start="2024-01-01", end="2027-02-26", daily=None):
    """Smooth INR prices: every asset grows at its own fixed daily rate, so expected values are exact."""
    from global_assets import cash_series
    idx = pd.bdate_range(start, end)
    g = {"NIFTY": .0010, "SP500": .0008, "NASDAQ100": .0006, "GOLD": .0004, "USBOND": .0002, "BTC": .002, "ETH": .001}
    g.update(daily or {})
    A = pd.DataFrame({a: 100 * (1 + r) ** np.arange(len(idx)) for a, r in g.items()}, index=idx)
    A["CASH"] = cash_series(idx)
    return A


def _sel_lib(month, chosen, latest=False, data_to=None, generated="2026-12-08T17:16+05:30", extra=()):
    e = {"month": month, "chosen": chosen}
    if latest:
        e.update(latest=True, data_to=data_to)
    return {"generated_at": generated, "demo": False, "selector": {"recent": [e, *extra]}}


def _ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_selector_ledger_ignores_the_provisional_mid_month_choice():
    from selector_ledger import official_choice
    nov = {"month": "2026-11-30", "chosen": ["bh_gold"]}
    lib = _sel_lib("2026-12-31", ["bh_nifty"], latest=True, data_to="2026-12-08", extra=[nov])
    assert official_choice(lib) == ("2026-11-30", ["bh_gold"])
    # run on 1 January with prices to 31 December: December is now final
    lib = _sel_lib("2026-12-31", ["bh_nifty"], latest=True, data_to="2026-12-31", generated="2027-01-01T10:30+05:30", extra=[nov])
    assert official_choice(lib) == ("2026-12-31", ["bh_nifty"])
    # run in January on stale prices: still not final
    lib = _sel_lib("2026-12-31", ["bh_nifty"], latest=True, data_to="2026-12-18", generated="2027-01-03T10:30+05:30", extra=[nov])
    assert official_choice(lib)[0] == "2026-11-30"


def test_selector_ledger_trades_only_after_the_decision_and_charges_costs():
    import selector_ledger as sl
    A = _sel_assets()
    lib = _sel_lib("2026-11-30", ["bh_nifty", "bh_gold"])
    led = sl.step({}, lib, A, _ts("2026-12-08 14:00"), 35000)
    assert led["slots"] == [] and led["equity"] == 35000 and led["pending"]["month"] == "2026-11-30"
    assert led["changed"]
    led = sl.step(led, lib, A, _ts("2026-12-09 14:00"), 35000)      # only the 8 Dec bar is final: no trade yet
    assert led["slots"] == [] and not led["changed"]
    led = sl.step(led, lib, A, _ts("2026-12-10 14:00"), 35000)      # bought at the 9 Dec close
    assert led["started"] == "2026-12-09" and led["pending"] is None
    assert [s["id"] for s in led["slots"]] == ["bh_nifty", "bh_gold", None]        # empty slot = liquid fund
    # backtest's costs: 0.5% per changed slot (2 of 3, halved from an empty start) + 0.2% of turnover
    third = 35000 * (1 - .005 * 1 / 3) / 3
    assert abs(led["equity"] - third * 3 * (1 - .002)) < .02, led["equity"]
    e0 = led["equity"]
    led = sl.step(led, lib, A, _ts("2026-12-17 14:00"), 35000)      # 5 more bars, each marked
    cash = A["CASH"].loc["2026-12-16"] / A["CASH"].loc["2026-12-09"]
    assert abs(led["equity"] - e0 / 3 * (1.001 ** 5 + 1.0004 ** 5 + cash)) < .02
    assert list(led["equity_curve"])[-5:] == ["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"]
    assert abs(led["nifty_return_pct"] - (1.001 ** 5 - 1) * 100) < .01


def test_selector_ledger_same_day_rerun_changes_nothing():
    import selector_ledger as sl
    A, lib = _sel_assets(), _sel_lib("2026-11-30", ["bh_nifty"])
    led = {}
    for d in ("2026-12-08", "2026-12-10", "2026-12-15"):
        led = sl.step(led, lib, A, _ts(d + " 14:00"), 35000)
    again = sl.step(led, lib, A, _ts("2026-12-15 16:00"), 35000)
    assert again == led


def test_selector_ledger_weights_match_the_backtest_rules():
    import selector_ledger as sl
    from library import _monthly, allocation_rules
    A = _sel_assets(daily={"GOLD": -.0005})
    ids = ["faber_trend", "all_weather", "top2_rotation"]
    led = sl.step({}, _sel_lib("2026-11-30", ids), A, _ts("2026-12-08 14:00"), 35000)
    M = _monthly(A.loc[:"2026-11-30"])
    for s in led["pending"]["slots"]:
        want = allocation_rules()[s["id"]][3](M, len(M) - 1)
        assert s["weights"].keys() == want.keys() and all(abs(s["weights"][a] - want[a]) < 1e-5 for a in want)


def test_selector_ledger_month_end_switch():
    import selector_ledger as sl
    A = _sel_assets()
    led = {}
    nov = _sel_lib("2026-11-30", ["bh_nifty", "bh_gold", "bh_sp500"])
    for d in ("2026-12-08", "2026-12-10", "2026-12-31"):
        led = sl.step(led, nov, A, _ts(d + " 14:00"), 35000)
    same = sl.step(led, _sel_lib("2026-12-31", ["bh_gold", "bh_nifty", "bh_sp500"]), A, _ts("2027-01-04 14:00"), 35000)
    assert same["pending"] and not same["changed"]                  # same three strategies: no Telegram line
    dec = _sel_lib("2026-12-31", ["bh_nifty", "bh_gold", "bh_btc"])
    led = sl.step(led, dec, A, _ts("2027-01-04 14:00"), 35000)
    assert led["changed"] and "Bitcoin" in led["changed"]
    led = sl.step(led, dec, A, _ts("2027-01-05 14:00"), 35000)
    before = led["equity"]
    assert [s["id"] for s in led["slots"]] == ["bh_nifty", "bh_gold", "bh_sp500"]
    led = sl.step(led, dec, A, _ts("2027-01-06 14:00"), 35000)      # 5 Jan close
    assert [s["id"] for s in led["slots"]] == ["bh_nifty", "bh_gold", "bh_btc"]
    vals = [s["value"] for s in led["slots"]]
    assert abs(vals[0] - vals[1]) < .02                             # back to a third each
    assert vals[2] < vals[0]                                        # only the new strategy pays entry turnover
    assert before * 1.0004 * .997 < led["equity"] < before * 1.001


def test_selector_ledger_swing_funnel_waits_in_cash_and_says_so():
    import selector_ledger as sl
    A, lib = _sel_assets(), _sel_lib("2026-11-30", ["swing_baseline", "bh_nifty"])
    led = {}
    for d in ("2026-12-08", "2026-12-10"):
        led = sl.step(led, lib, A, _ts(d + " 14:00"), 35000)
    s = led["slots"][0]
    assert s["id"] == "swing_baseline" and s["untracked"] and list(s["weights"]) == ["CASH"]


def test_rule_ids_match_the_library_rules():
    from library import RULE_IDS, signal_rules
    P, f = _rule_panel()
    assert set(RULE_IDS) == set(signal_rules(P, f, CFG))
    import selector_ledger as sl
    sig = sl.rule_signals(P, f, CFG, {"turtle55"})
    assert list(sig) == ["turtle55"] and sig["turtle55"]["entry"].shape == P["C"].shape
    e = sig["turtle55"]["entry"]
    assert e.iloc[-1].all() and not e.iloc[:199].any().any()          # rising closes break out; < 200 days isn't liquid


def _path_panel(closes, spread=1.0):
    """One stock (AAA) following `closes` (high/low = close ± spread), plus a flat filler (BBB)."""
    from strategy import build_panel, features
    idx = pd.bdate_range("2025-06-02", periods=len(closes))
    rows = []
    for i, d in enumerate(idx):
        for s, c, pc in (("AAA", closes[i], closes[max(i - 1, 0)]), ("BBB", 100.0, 100.0)):
            rows.append({"date": d, "symbol": s, "open": c, "high": c + spread, "low": c - spread, "close": c,
                         "prev_close": pc, "volume": 1e6, "turnover_cr": 100.0})
    P = build_panel(pd.DataFrame(rows))
    return P, features(P, pd.Series(100.0, index=idx), CFG)


def test_donchian_20_10_enters_on_a_20_day_high_and_exits_on_a_10_day_low():
    from library import signal_rules
    closes = [100.0] * 40 + [102.0, 104.0, 106.0] + [106.0] * 5 + [100.0, 95.0]
    P, f = _path_panel(closes)
    r = signal_rules(P, f, CFG)["donchian20"]
    j = list(P["C"].columns).index("AAA")
    en, ex = r["entry"][:, j], r["exit"][:, j]
    assert not en[:40].any() and en[40]                 # 102 closes above the prior 20-day high (101)
    assert not ex[:48].any()                            # nothing below the prior 10-day low while flat / rising
    assert ex[49]                                       # 95 is below the prior 10-day low (99)
    assert "Donchian" in r["label"] and r["source"]


def test_macd_12_26_9_enters_on_the_signal_line_cross_and_exits_below_it():
    from library import signal_rules
    closes = [100.0] * 60 + [100.0 + i for i in range(1, 16)] + [115.0 - 3 * i for i in range(1, 11)]
    P, f = _path_panel(closes)
    r = signal_rules(P, f, CFG)["macd"]
    j = list(P["C"].columns).index("AAA")
    en, ex = r["entry"][:, j], r["exit"][:, j]
    assert not en[:60].any() and en[60]                 # first up-day: MACD leaves 0, the 9-day signal lags
    assert en.sum() == 1                                # a cross, not a state: one entry for one up-leg
    assert not ex[60:75].any() and ex[-1]               # out once MACD falls below its signal line
    assert "MACD" in r["label"] and "Appel" in r["source"]


def test_adx_14_trend_enters_when_adx_is_above_25_with_plus_di_on_top_and_exits_on_the_di_cross():
    from library import signal_rules
    # A choppy flat base (ADX low), a steady climb (ADX rises past 25, +DI over -DI), then a steady fall.
    base = [100.0 + (1.0 if i % 2 else -1.0) for i in range(60)]
    closes = base + [100.0 + 2 * i for i in range(1, 41)] + [180.0 - 3 * i for i in range(1, 16)]
    P, f = _path_panel(closes)
    r = signal_rules(P, f, CFG)["adx_trend"]
    j = list(P["C"].columns).index("AAA")
    en, ex = r["entry"][:, j], r["exit"][:, j]
    assert not en[:60].any()                            # no trend in the choppy base: ADX stays below 25
    assert en[60:100].any() and en[99]                  # the climb pushes ADX past 25 with +DI above -DI
    first = int(np.argmax(en))
    assert first > 61                                   # ADX needs time to build: not on the first up-day
    assert not ex[first:100].any()                      # no exit while +DI leads
    assert ex[-1] and not en[-1]                        # -DI over +DI in the fall: out, and no re-entry
    assert "ADX" in r["label"] and "Wilder" in r["source"]


def test_keltner_10_day_channel_enters_above_the_upper_line_and_exits_below_the_lower_line():
    from library import signal_rules
    # Flat at 100 with a ±1 range: typical price 100, average range 2 → channel 98–102.
    closes = [100.0] * 30 + [103.0, 104.0] + [100.0] * 3 + [97.0]
    P, f = _path_panel(closes)
    r = signal_rules(P, f, CFG)["keltner"]
    j = list(P["C"].columns).index("AAA")
    en, ex = r["entry"][:, j], r["exit"][:, j]
    assert not en[:30].any() and en[30]                 # 103 closes above the 10-day typical price + 10-day range (≈102.3)
    assert not ex[:35].any()                            # 100 is inside the channel: hold
    assert ex[35] and not en[35]                        # 97 is below the lower line (≈97.9): out
    assert "Keltner" in r["label"] and "Keltner" in r["source"]


def test_ibs_buys_a_close_in_the_bottom_fifth_of_the_range_above_the_200_day_and_sells_in_the_top_fifth():
    from library import signal_rules
    from strategy import build_panel, features
    # AAA climbs 0.1/day with the close mid-range (IBS 0.5); then IBS 0.2 (not below), 0.1 (buy), 0.5, 0.95 (sell),
    # then a zero-range day (no IBS: nothing happens). BBB falls steadily, always closing near its low: below its
    # 200-day, so its low IBS never buys.
    n = 215
    idx = pd.bdate_range("2025-01-01", periods=n)
    hl = {210: (4.0, 1.0), 211: (9.0, 1.0), 212: (1.0, 1.0), 213: (0.5, 9.5), 214: (0.0, 0.0)}
    rows = []
    for i, d in enumerate(idx):
        c = 100 + 0.1 * i
        up, dn = hl.get(i, (1.0, 1.0))
        rows.append({"date": d, "symbol": "AAA", "open": c, "high": c + up, "low": c - dn, "close": c,
                     "prev_close": c - 0.1, "volume": 1e6, "turnover_cr": 100.0})
        b = 300 - 0.5 * i
        rows.append({"date": d, "symbol": "BBB", "open": b + 1, "high": b + 2, "low": b - 0.05, "close": b,
                     "prev_close": b + 0.5, "volume": 1e6, "turnover_cr": 100.0})
    P = build_panel(pd.DataFrame(rows))
    f = features(P, pd.Series(100.0, index=idx), CFG)
    r = signal_rules(P, f, CFG)["ibs"]
    cols = list(P["C"].columns)
    a, b = cols.index("AAA"), cols.index("BBB")
    en, ex = r["entry"][:, a], r["exit"][:, a]
    assert not en[:211].any()                           # IBS 0.5 and exactly 0.2 are not "below 0.2"
    assert en[211] and not ex[211]                      # IBS 0.1 above the 200-day: buy
    assert not en[212] and not ex[212]                  # IBS 0.5: hold
    assert ex[213] and not en[213]                      # IBS 0.95 > 0.8: sell
    assert not en[214] and not ex[214]                  # high == low: no IBS, no signal
    assert not r["entry"][:, b].any()                   # below the 200-day: never bought however low the close
    assert r["rank"][211, a] > r["rank"][210, a]        # the lower the IBS, the higher the rank
    assert r.get("max_hold") is None                    # the published rule has no time stop
    assert "IBS" in r["label"] and "Pagonidis" in r["source"]


def _rule_panel():
    from strategy import build_panel, features
    idx = pd.bdate_range("2025-06-02", periods=260)
    rows = [{"date": d, "symbol": s, "open": 100 + i, "high": 100 + i, "low": 99 + i, "close": 100 + i, "prev_close": 99 + i,
             "volume": 1e6, "turnover_cr": 100.0} for i, d in enumerate(idx) for s in ("AAA", "BBB")]
    P = build_panel(pd.DataFrame(rows))
    return P, features(P, pd.Series(range(len(idx)), index=idx, dtype=float) + 100, CFG)


def _rule_sigs(S, entries=None, exits=None, rank=None, max_hold=None):
    """Signals as selector_ledger.rule_signals returns them: date × symbol frames, entry already liquid-filtered."""
    z = pd.DataFrame(False, index=S.index, columns=S.columns)
    en, ex = z.copy(), z.copy()
    for d, syms in (entries or {}).items():
        en.loc[d, list(syms)] = True
    for d, syms in (exits or {}).items():
        ex.loc[d, list(syms)] = True
    rk = pd.DataFrame({c: float((rank or {}).get(c, 0)) for c in S.columns}, index=S.index)
    return {"entry": en, "exit": ex, "rank": rk, "max_hold": max_hold}


def test_selector_ledger_follows_a_rule_strategy_from_its_own_signals():
    import selector_ledger as sl
    A, S = _sel_assets(), _sel_stocks()
    lib = _sel_lib("2026-11-30", ["golden_cross", "bh_nifty"])
    sig = {"golden_cross": _rule_sigs(S, {"2026-12-10": ["AAA", "BBB"]}, {"2026-12-15": ["AAA"]}, {"AAA": 2, "BBB": 1})}
    led = {}
    for d in ("2026-12-08", "2026-12-10"):                                  # trades at the 9 Dec close
        led = sl.step(led, lib, A, _ts(d + " 14:00"), 35000, stocks=S, rules=sig)
    s = led["slots"][0]
    assert s["id"] == "golden_cross" and not s.get("untracked") and s["stocks"] == [] and s["rule"]["slots"] == 5
    v0 = s["value"]
    led = sl.step(led, lib, A, _ts("2026-12-14 14:00"), 35000, stocks=S, rules=sig)
    s = led["slots"][0]                                                     # 10 Dec signal → bought at the 11 Dec close
    assert s["stocks"] == ["AAA", "BBB"] and s["rule"]["since"] == {"AAA": "2026-12-11", "BBB": "2026-12-11"}
    c = sl.ASSET_COST
    V = v0 * A["CASH"]["2026-12-11"] / A["CASH"]["2026-12-09"]
    a = V / 5
    assert abs(s["value"] - (V - 2 * a * c)) < .01, (s["value"], V)
    led = sl.step(led, lib, A, _ts("2026-12-17 14:00"), 35000, stocks=S, rules=sig)
    s = led["slots"][0]                                                     # 15 Dec exit → sold at the 16 Dec close
    assert s["stocks"] == ["BBB"] and "STK:AAA" not in s["hold"]
    want = a * (1 - c) * 0.999 ** 3 + a * (1 - c) * 1.002 ** 3 * (1 - c) + (V - 2 * a) * A["CASH"]["2026-12-16"] / A["CASH"]["2026-12-11"]
    assert abs(s["value"] - want) < .01, (s["value"], want)


def test_selector_ledger_rule_slot_limits_places_and_max_hold():
    import selector_ledger as sl
    A = _sel_assets()
    S = _sel_stocks(growth={k: 0.0 for k in "DEFGH"})
    lib = _sel_lib("2026-11-30", ["rsi2"])
    rank = {"AAA": 1, "BBB": 7, "CCC": 6, "D": 5, "E": 4, "F": 3, "G": 2, "H": 0}
    sig = {"rsi2": _rule_sigs(S, {"2026-12-10": list(S.columns)}, rank=rank, max_hold=2)}
    led = {}
    for d in ("2026-12-08", "2026-12-10", "2026-12-14"):
        led = sl.step(led, lib, A, _ts(d + " 14:00"), 35000, stocks=S, rules=sig)
    assert led["slots"][0]["stocks"] == ["BBB", "CCC", "D", "E", "F"]        # five places, best ranks first
    led = sl.step(led, lib, A, _ts("2026-12-15 14:00"), 35000, stocks=S, rules=sig)
    assert led["slots"][0]["rule"]["orders"] is None and len(led["slots"][0]["stocks"]) == 5
    led = sl.step(led, lib, A, _ts("2026-12-16 14:00"), 35000, stocks=S, rules=sig)
    assert sorted(led["slots"][0]["rule"]["orders"]["sell"]) == ["BBB", "CCC", "D", "E", "F"]   # held 2 days
    led = sl.step(led, lib, A, _ts("2026-12-17 14:00"), 35000, stocks=S, rules=sig)
    s = led["slots"][0]
    assert s["stocks"] == [] and set(s["hold"]) == {"CASH"}


def test_selector_ledger_rule_slot_keeps_positions_across_months_and_without_signals():
    import selector_ledger as sl
    A, S = _sel_assets(), _sel_stocks()
    sig = {"golden_cross": _rule_sigs(S, {"2026-12-10": ["BBB"]})}
    nov = _sel_lib("2026-11-30", ["golden_cross", "bh_nifty"])
    led = {}
    for d in ("2026-12-08", "2026-12-10", "2026-12-14"):
        led = sl.step(led, nov, A, _ts(d + " 14:00"), 35000, stocks=S, rules=sig)
    assert led["slots"][0]["stocks"] == ["BBB"]
    led = sl.step(led, nov, A, _ts("2026-12-21 14:00"), 35000, stocks=S)   # scan gave no signals: just hold
    assert led["slots"][0]["stocks"] == ["BBB"]
    dec = _sel_lib("2026-12-31", ["bh_nifty", "golden_cross"])
    for d in ("2027-01-04", "2027-01-05", "2027-01-06"):
        led = sl.step(led, dec, A, _ts(d + " 14:00"), 35000, stocks=S, rules=sig)
    assert led["month"] == "2026-12-31"
    s = next(x for x in led["slots"] if x["id"] == "golden_cross")
    assert s["stocks"] == ["BBB"] and s["rule"]["since"] == {"BBB": "2026-12-11"}     # not sold by the re-pick
    assert abs(s["value"] - led["slots"][0]["value"]) < .05 * s["value"]


def test_selector_ledger_asks_for_rule_signals_only_when_needed():
    import tempfile
    import selector_ledger as sl
    A, S = _sel_assets(), _sel_stocks()
    asked = []
    src = lambda ids: asked.append(sorted(ids)) or {i: _rule_sigs(S) for i in ids}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ledger_selector.json"
        sl.update(p, _sel_lib("2026-11-30", ["bh_nifty"]), A, 35000, now=_ts("2026-12-08 14:00"), stocks=S, rule_source=src)
        assert asked == []
        sl.update(p, _sel_lib("2026-11-30", ["turtle55", "bh_nifty"]), A, 35000, now=_ts("2026-12-08 14:00"), stocks=S, rule_source=src)
        assert asked == [["turtle55"]]


def _sel_stocks(start="2026-09-01", end="2027-01-29", growth=None, scale=1.0):
    idx = pd.bdate_range(start, end)
    g = {"AAA": .002, "BBB": -.001, "CCC": 0.0}
    g.update(growth or {})
    return pd.DataFrame({s: 100 * scale * (1 + r) ** np.arange(len(idx)) for s, r in g.items()}, index=idx)


def _mholding(picked_on="2026-11-30", as_of="2026-12-04", hold=("AAA", "BBB"), today=("AAA", "CCC"), cash=False):
    row = lambda xs: [{"symbol": s, "close": 100.0} for s in xs]
    return {"kind": "monthly", "as_of": as_of, "picked_on": picked_on, "slot": 2333, "cash": cash,
            "hold": [] if cash else row(hold), "cash_today": cash, "today": [] if cash else row(today)}


def test_selector_ledger_tracks_a_monthly_stock_strategy_with_its_month_end_list():
    import selector_ledger as sl
    A, S = _sel_assets(), _sel_stocks()
    lib = _sel_lib("2026-11-30", ["m_lowvol", "bh_nifty"])
    lib["current_holdings"] = {"m_lowvol": _mholding()}
    led = {}
    for d in ("2026-12-08", "2026-12-10"):
        led = sl.step(led, lib, A, _ts(d + " 14:00"), 35000, stocks=S)
    s = led["slots"][0]
    assert s["id"] == "m_lowvol" and not s.get("untracked") and s["stocks"] == ["AAA", "BBB"]
    assert abs(s["weights"]["STK:AAA"] - 1 / 15) < 1e-6 and abs(s["weights"]["CASH"] - 13 / 15) < 1e-6
    v0 = s["value"]
    led = sl.step(led, lib, A, _ts("2026-12-17 14:00"), 35000, stocks=S)      # 5 more closes
    cash = A["CASH"].loc["2026-12-16"] / A["CASH"].loc["2026-12-09"]
    want = v0 * (1.002 ** 5 / 15 + 0.999 ** 5 / 15 + 13 / 15 * cash)
    assert abs(led["slots"][0]["value"] - want) < .01, (led["slots"][0]["value"], want)


def test_selector_ledger_stock_list_rules_month_end_cash_missing_and_stale():
    import selector_ledger as sl
    A, S = _sel_assets(), _sel_stocks()
    plan = lambda h, stocks=S: sl.step({}, dict(_sel_lib("2026-11-30", ["m_lowvol"]), current_holdings={"m_lowvol": h}),
                                       A, _ts("2026-12-08 14:00"), 35000, stocks=stocks)["pending"]["slots"][0]
    # library built on the month's last bar: its "today" list is the month-end list
    s = plan(_mholding(picked_on="2026-10-31", as_of="2026-11-30"))
    assert s["stocks"] == ["AAA", "CCC"]
    assert plan(_mholding(cash=True))["weights"] == {"CASH": 1.0} and not plan(_mholding(cash=True)).get("untracked")
    s = plan(_mholding(), stocks=S.drop(columns="BBB"))                     # no price for BBB: its share waits in cash
    assert s["stocks"] == ["AAA"] and s["missing"] == ["BBB"] and abs(s["weights"]["CASH"] - 14 / 15) < 1e-6
    s = plan(_mholding(picked_on="2026-10-31", as_of="2026-10-31"))          # list from another month: not tracked
    assert s["untracked"] and s["weights"] == {"CASH": 1.0}
    assert sl.step({}, _sel_lib("2026-11-30", ["m_lowvol"]), A, _ts("2026-12-08 14:00"), 35000)["pending"]["slots"][0]["untracked"]


def test_selector_ledger_stock_slot_survives_a_split_adjusted_history():
    import selector_ledger as sl
    A, S = _sel_assets(), _sel_stocks(growth={"AAA": 0.0, "BBB": 0.0})
    lib = dict(_sel_lib("2026-11-30", ["m_lowvol"]), current_holdings={"m_lowvol": _mholding()})
    led = {}
    for d in ("2026-12-08", "2026-12-10", "2026-12-14"):
        led = sl.step(led, lib, A, _ts(d + " 14:00"), 35000, stocks=S)
    v = led["slots"][0]["value"]
    S2 = S.copy(); S2["AAA"] = 50.0                                          # 1:2 split: whole history re-scaled
    led = sl.step(led, lib, A, _ts("2026-12-15 14:00"), 35000, stocks=S2)
    cash = A["CASH"].loc["2026-12-14"] / A["CASH"].loc["2026-12-11"]
    assert abs(led["slots"][0]["value"] - v * (2 / 15 + 13 / 15 * cash)) < .01


def test_selector_ledger_survives_missing_assets_late_prices_and_dividends():
    import selector_ledger as sl
    A, lib = _sel_assets(daily={"NIFTY": 0.0, "USBOND": 0.0}), _sel_lib("2026-11-30", ["bh_nifty", "all_weather"])
    # a download missing an asset can't set the weights (the rules would silently skip it)
    led = sl.step({}, lib, A.drop(columns="GOLD"), _ts("2026-12-08 14:00"), 35000)
    assert led["pending"] is None and led["slots"] == []
    assert sl.step(led, lib, None, _ts("2026-12-08 14:00"), 35000)["equity"] == 35000     # Yahoo down
    lib = _sel_lib("2026-11-30", ["bh_nifty"])
    for d in ("2026-12-08", "2026-12-10"):
        led = sl.step(led, lib, A, _ts(d + " 14:00"), 35000)
    v0 = led["slots"][0]["value"]
    led = sl.step(led, lib, A.drop(columns="NIFTY"), _ts("2026-12-11 14:00"), 35000)
    assert led["slots"][0]["value"] == v0                           # no price: last known value
    # Yahoo filled 10 Dec late at +10%: the gain must not be lost
    B = A.copy()
    B.loc["2026-12-10":, "NIFTY"] *= 1.1
    led = sl.step(led, lib, B, _ts("2026-12-14 14:00"), 35000)
    assert abs(led["slots"][0]["value"] / v0 - 1.1) < 1e-5
    # dividends: US bond history is re-scaled down at each payout while the latest price is unchanged
    slot = {"id": "x", "weights": {"USBOND": 1.0}, "hold": {"USBOND": {"units": 10, "px": 100.0, "date": "2026-12-10"}}}
    C = A.copy()
    C["USBOND"] = 100.0
    C.loc[:"2026-12-10", "USBOND"] = 99.0
    sl._mark(slot, C, pd.Timestamp("2026-12-11"))
    assert abs(slot["value"] - 10 * 100 * 100 / 99) < .01


def test_selector_ledger_file_never_mixes_demo_and_real():
    import tempfile
    import selector_ledger as sl
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ledger_selector.json"
        demo = sl.update(p, None, None, 35000, demo=True)
        assert demo["demo"] and demo["slots"] and len(demo["equity_curve"]) > 5
        real = sl.update(p, _sel_lib("2026-11-30", ["bh_nifty"]), _sel_assets(), 35000, now=_ts("2026-12-08 14:00"))
        assert not real["demo"] and real["slots"] == [] and real["equity"] == 35000
        sl.update(p, None, None, 35000, demo=True)
        assert json.loads(p.read_text())["demo"] is False


def test_selector_change_gets_one_telegram_line():
    from notify import build_message
    base = {"as_of": "2026-12-08", "picks": []}
    assert "Selector" not in build_message(dict(base, selector_paper={"changed": None}), CFG)
    m = build_message(dict(base, selector_paper={"changed": "A & B"}), CFG)
    assert m.count("Selector") == 1 and "A &amp; B" in m


def test_asset_funds_map_holdings_to_the_top_fund_of_each_bucket():
    import library
    from global_assets import ASSETS, SECTORS
    top = lambda code, name: {"top": [{"code": code, "name": name, "cagr_3y": 9.5}, {"code": 1, "name": "Runner-up"}]}
    mf = {"nav_date": "2026-12-01", "buckets": {"idx_n50": top(118741, "Nifty 50 Fund - Direct Growth"),
                                                  "gold": top(200, "Gold FoF - Direct Growth"),
                                                  "liquid": top(300, "Liquid Fund - Direct Growth")}}
    m = library.asset_funds(mf)
    assert set(m) == set(ASSETS) | set(SECTORS) | {"CASH"}                      # every asset the strategies can hold is named
    assert m["NIFTY"]["fund"] == "Nifty 50 Fund - Direct Growth" and m["NIFTY"]["code"] == 118741
    assert m["NIFTY"]["from"] == "mf" and m["NIFTY"]["nav_date"] == "2026-12-01"
    assert m["GOLD"]["code"] == 200 and m["CASH"]["code"] == 300
    for a in ("SP500", "NASDAQ100"):                            # overseas fund-of-funds: named, with the closure caveat
        assert m[a]["from"] == "named" and "Fund" in m[a]["fund"] and "overseas" in m[a]["note"].lower()
        assert m[a].get("code") is None
    for a in ("USBOND", "BTC", "ETH"):
        assert m[a]["note"]
    for a in SECTORS:
        assert m[a]["from"] == "named" and "ETF" in m[a]["fund"] and m[a]["note"]
    # no mf.json (or an empty bucket): fall back to the generic description, never crash or invent a fund
    m0 = library.asset_funds(None)
    assert m0["NIFTY"]["from"] == "generic" and m0["NIFTY"].get("code") is None and m0["NIFTY"]["fund"]
    m1 = library.asset_funds({"buckets": {"idx_n50": {"top": []}}})
    assert m1["NIFTY"]["from"] == "generic"
    # the library writer attaches the map from the real mf.json
    import bt_report
    assert bt_report.MF.name == "mf.json"


def _sector_assets(daily, start="2024-01-01", end="2026-11-30"):
    """_sel_assets plus the ten sector indices, each growing at its own fixed daily rate (default: flat)."""
    from global_assets import SECTORS
    return _sel_assets(start, end, daily={**{a: 0.0 for a in SECTORS}, **daily})


def test_sector_rotation_holds_the_top_3_sectors_by_6_month_return():
    import library
    from global_assets import SECTORS
    assert len(SECTORS) == 10                                       # Faber's ten sectors, top three
    A = _sector_assets({"SEC_IT": .003, "SEC_AUTO": .002, "SEC_METAL": .001, "SEC_BANK": .0005})
    # Pharma led for years but has gone nowhere for 6 months: only the last 6 months count
    A["SEC_PHARMA"] = np.where(A.index < "2026-05-01", np.linspace(1, 900, len(A)), 900.0)
    label, source, market, fn = library.allocation_rules()["sector_rotation"]
    M = library._monthly(A)
    w = fn(M, len(M) - 1)
    assert set(w) == {"SEC_IT", "SEC_AUTO", "SEC_METAL"} and all(abs(x - 1 / 3) < 1e-9 for x in w.values())
    assert "Faber" in source and market == "Indian sectors (ETFs)"
    # no cash filter in the rule: it stays in the three best sectors even when all of them fall
    M2 = library._monthly(_sector_assets({a: -.001 * (k + 1) for k, a in enumerate(SECTORS)}))
    assert set(fn(M2, len(M2) - 1)) == set(list(SECTORS)[:3])


def test_sector_rotation_waits_for_enough_sector_history_and_skips_a_sector_without_prices():
    import library
    from global_assets import SECTORS
    fn = library.allocation_rules()["sector_rotation"][3]
    A = _sector_assets({a: .001 * (k + 1) for k, a in enumerate(SECTORS)})
    late = list(SECTORS)[:5]
    A.loc[:"2025-06-30", late] = np.nan                             # five sectors start in July 2025
    M = library._monthly(A)
    at = lambda d: fn(M.loc[:d], len(M.loc[:d]) - 1)
    assert at("2025-06-30") is None and at("2025-12-31") is None    # five sectors can't give a top three of ten
    assert at("2026-01-31") is not None
    assert library.run_allocation(A, fn).index[0] == pd.Timestamp("2026-02-28")
    best = list(SECTORS)[-1]
    M.loc["2026-11-30", best] = np.nan                              # the leader's price feed died
    w = fn(M, len(M) - 1)
    assert best not in w and len(w) == 3
    assert fn(M.drop(columns=list(SECTORS)), len(M) - 1) is None


def test_global_assets_fetch_adds_sector_indices_in_rupees_and_drops_a_dead_feed():
    import contextlib, io, types
    import global_assets as ga
    idx = pd.bdate_range("2024-01-01", periods=600)
    tick = [t for t, _, _ in ga.ASSETS.values()] + [ga.FX] + [t for t, _ in ga.SECTORS.values()]
    raw = pd.DataFrame(100.0, index=idx, columns=tick)
    raw[ga.FX] = 80.0
    auto, it = ga.SECTORS["SEC_AUTO"][0], ga.SECTORS["SEC_IT"][0]
    raw.loc[idx[-3]:, it] = np.nan                                  # a few late days: last close carried
    raw.loc[idx[-40]:, auto] = np.nan                               # stopped two months ago: not a flat price
    class Gone:
        def __init__(self, t): pass
        def history(self, **k): raise OSError("gone")
    fake = types.SimpleNamespace(download=lambda t, **k: pd.concat({"Close": raw[list(t)]}, axis=1), Ticker=Gone)
    had = sys.modules.get("yfinance")
    sys.modules["yfinance"] = fake
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            A = ga.fetch()
            raw[auto] = np.nan                                      # never came at all: the other assets still do
            B = ga.fetch()
    finally:
        sys.modules.pop("yfinance")
        if had is not None:
            sys.modules["yfinance"] = had
    assert A["SEC_IT"].iloc[-1] == 100 and A["SP500"].iloc[-1] == 8000       # sectors are already in rupees
    assert pd.isna(A["SEC_AUTO"].iloc[-1]) and A["SEC_AUTO"].iloc[0] == 100
    assert B["NIFTY"].notna().all() and ("SEC_AUTO" not in B or B["SEC_AUTO"].isna().all())


def test_selector_ledger_tracks_sector_rotation_and_waits_for_every_sector():
    import selector_ledger as sl
    A = _sector_assets({"SEC_IT": .003, "SEC_AUTO": .002, "SEC_METAL": .001}, end="2027-02-26")
    lib = _sel_lib("2026-11-30", ["sector_rotation"])
    for B in (A.drop(columns="SEC_IT"), A.assign(SEC_IT=A["SEC_IT"].where(A.index < "2026-11-02"))):
        led = sl.step({}, lib, B, _ts("2026-12-08 14:00"), 35000)    # the leader's prices are missing: don't rank without it
        assert led["pending"] is None and led["slots"] == []
        other = sl.step({}, _sel_lib("2026-11-30", ["bh_nifty"]), B, _ts("2026-12-08 14:00"), 35000)
        assert other["pending"]                                      # strategies without sectors don't wait for them
    for d in ("2026-12-08", "2026-12-10"):
        led = sl.step(led, lib, A, _ts(d + " 14:00"), 35000)
    s = led["slots"][0]
    assert set(s["weights"]) == {"SEC_IT", "SEC_AUTO", "SEC_METAL"} and not s.get("untracked")
    v0 = s["value"]
    led = sl.step(led, lib, A, _ts("2026-12-11 14:00"), 35000)
    assert abs(led["slots"][0]["value"] / v0 - (1 + (.003 + .002 + .001) / 3)) < 1e-5


def test_sector_rotation_is_in_the_library_report():
    hist, nifty = make_long_history(years=3, n_stocks=40)
    import bt_report
    from global_assets import SECTORS
    lib = bt_report.run(hist, nifty, CFG, demo=True).pop("_library")
    row = next(r for r in lib["strategies"] if r["id"] == "sector_rotation")
    assert row["all"]["months"] > 24
    w = lib["current_allocations"]["sector_rotation"]
    assert len(w) == 3 and set(w) <= set(SECTORS)
    html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert all(f"{a}:" in html for a in SECTORS)                     # the app has a plain name for each



# ---- Nifty valuation timing (Franklin India Dynamic PE Ratio FoF bands, month-end Nifty 50 P/E as NSE published it)
def _pe_assets(pes: dict, start="2023-01-02", end="2024-12-31"):
    """Flat Nifty + liquid fund, with NSE's Nifty 50 P/E on the given month ends ("YYYY-MM": pe)."""
    A = _flat_assets(start, end)
    A["NIFTY_PE"] = np.nan
    for m, pe in pes.items():
        A.loc[A.index[A.index.to_period("M") == pd.Period(m)][-1], "NIFTY_PE"] = pe
    return A


def test_pe_bands_follow_the_published_table_band_by_band():
    import library
    label, source, market, fn = library.allocation_rules()["pe_bands"]
    assert "Franklin" in source and market == "Global assets (INR)"
    # equity = middle of each published band's range: ≤12 → 90–100%, 12–16 → 70–90%, … , above 28 → 0–10%
    for pe, eq in [(9, .95), (12, .95), (12.01, .80), (16, .80), (17, .60), (20, .60), (21.3, .40), (24, .40),
                   (25, .20), (28, .20), (28.3, .05), (33.6, .05)]:
        M = library._monthly(_pe_assets({"2023-06": pe}, end="2023-06-30"))
        w = fn(M, len(M) - 1)
        assert w == {"NIFTY": eq, "CASH": round(1 - eq, 2)}, (pe, w)


def test_pe_bands_wait_for_a_pe_and_never_use_a_stale_or_later_one():
    import library
    fn = library.allocation_rules()["pe_bands"][3]
    M = library._monthly(_pe_assets({"2023-06": 13, "2023-09": 27}))
    assert fn(M.loc[:"2023-05"], 4) is None                         # no P/E yet: the strategy hasn't started
    assert fn(M.loc[:"2023-06"], 5)["NIFTY"] == .80
    assert fn(M.loc[:"2023-08"], 7)["NIFTY"] == .80                 # a missing month-end file: last P/E, up to 2 months old
    assert fn(M.loc[:"2023-09"], 8)["NIFTY"] == .20
    assert fn(M.loc[:"2023-12"], 11) is None                        # silent for 3 months: don't trade on it
    e = library.run_allocation(_pe_assets({m: 30 for m in pd.period_range("2023-01", "2024-12", freq="M").astype(str)}),
                               fn, cost=0.0)
    assert e.index[0] == pd.Timestamp("2023-02-28")                 # the curve starts once the first P/E exists


def _index_file(date: str, pe, name="Nifty 50"):
    d = pd.Timestamp(date)
    return ("Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,Points Change,"
            "Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield\n"
            f"Nifty Bank,{d:%d-%m-%Y},1,1,1,1,0,0,1,1,15.1,2.1,0.9\n"
            f"{name},{d:%d-%m-%Y},1,1,1,25000,0,0,1,1,{pe},3.2,1.3\n").encode()


class _FakeNSE:
    """Serves NSE's daily index file for `files` {served-as date: (date inside the file, P/E)}; logs every request."""
    def __init__(self, files):
        import types
        self.files, self.asked, self.types = files, [], types

    def get(self, url, tries=3, timeout=30):
        d = pd.to_datetime(url.rsplit("_", 1)[1][:8], format="%d%m%Y").date().isoformat()
        self.asked.append(d)
        if d not in self.files:
            return None
        inside, pe = self.files[d]
        return self.types.SimpleNamespace(content=_index_file(inside, pe), status_code=200)


def test_nifty_pe_history_reads_month_end_index_files_and_caches_finished_months(tmp=None):
    import tempfile
    import valuation
    files = {"2024-01-31": ("2024-01-31", 22.5),
             "2024-02-29": ("2024-02-28", 23.0),    # a holiday served under the month-end name: the file's own date counts
             "2024-03-28": ("2024-03-28", 21.0),    # 29 March missing (holiday): step back to the last file of the month
             "2024-04-30": ("2024-04-30", "-"),     # a file without a P/E is no P/E
             "2024-04-29": ("2024-04-29", 20.4),
             "2024-05-09": ("2024-05-09", 19.9)}    # the month in progress: its latest file so far
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "nifty_pe.csv"
        nse = _FakeNSE(files)
        v = valuation.nifty_pe_history(nse, cache, start="2024-01", today=pd.Timestamp("2024-05-10"))
        assert v.to_dict() == {pd.Timestamp("2024-01-31"): 22.5, pd.Timestamp("2024-02-28"): 23.0,
                               pd.Timestamp("2024-03-28"): 21.0, pd.Timestamp("2024-04-29"): 20.4,
                               pd.Timestamp("2024-05-09"): 19.9}
        assert "2024-05-10" not in nse.asked                        # today's file isn't out at scan time: never asked
        again = _FakeNSE(files)
        v2 = valuation.nifty_pe_history(again, cache, start="2024-01", today=pd.Timestamp("2024-05-10"))
        assert v2.equals(v) and set(again.asked) <= {f"2024-05-{d:02d}" for d in range(1, 10)}   # finished months come from the cache


def test_nifty_pe_history_retries_a_recent_missing_month_but_not_an_old_one():
    import tempfile
    import valuation
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "nifty_pe.csv"
        nse = _FakeNSE({"2024-03-28": ("2024-03-28", 21.0)})
        v = valuation.nifty_pe_history(nse, cache, start="2023-12", today=pd.Timestamp("2024-04-03"))
        assert list(v) == [21.0]
        late = _FakeNSE({"2024-03-28": ("2024-03-28", 21.0), "2024-02-29": ("2024-02-29", 23.0),
                         "2023-12-29": ("2023-12-29", 24.0)})
        v2 = valuation.nifty_pe_history(late, cache, start="2023-12", today=pd.Timestamp("2024-04-03"))
        # February was missing only a month ago: asked again and found; December was given up on
        assert v2.to_dict() == {pd.Timestamp("2024-02-29"): 23.0, pd.Timestamp("2024-03-28"): 21.0}
        assert "2023-12-29" not in late.asked


def test_with_pe_puts_each_pe_on_the_assets_last_day_of_that_month():
    import valuation
    A = _flat_assets("2024-01-01", "2024-04-30").drop(index=pd.Timestamp("2024-03-29"))
    pe = pd.Series({pd.Timestamp("2024-02-29"): 23.0, pd.Timestamp("2024-03-29"): 21.0, pd.Timestamp("2024-05-02"): 20.0})
    B = valuation.with_pe(A, pe)
    assert B.drop(columns="NIFTY_PE").equals(A) and B.index.equals(A.index)
    assert B["NIFTY_PE"].dropna().to_dict() == {pd.Timestamp("2024-02-29"): 23.0, pd.Timestamp("2024-03-28"): 21.0}
    assert valuation.with_pe(A, None).equals(A) and valuation.with_pe(None, pe) is None


def test_pe_bands_is_in_the_library_report_and_the_selector_ledger():
    hist, nifty = make_long_history(years=3, n_stocks=40)
    import bt_report
    import selector_ledger as sl
    lib = bt_report.run(hist, nifty, CFG, demo=True).pop("_library")
    row = next(r for r in lib["strategies"] if r["id"] == "pe_bands")
    assert row["all"]["months"] > 24
    assert set(lib["current_allocations"]["pe_bands"]) == {"NIFTY", "CASH"}
    A = _sel_assets("2026-06-01", "2026-12-10")
    A["NIFTY_PE"] = np.nan
    early = sl.step({}, _sel_lib("2026-11-30", ["pe_bands"]), A, _ts("2026-12-08 14:00"), 35000)
    assert early["pending"] is None                                 # November's P/E not in yet: wait, don't guess
    A.loc["2026-10-30", "NIFTY_PE"], A.loc["2026-11-30", "NIFTY_PE"] = 26.0, 21.3
    led = {}
    for d in ("2026-12-08", "2026-12-10"):
        led = sl.step(led, _sel_lib("2026-11-30", ["pe_bands"]), A, _ts(d + " 14:00"), 35000)
    assert led["slots"][0]["weights"] == {"NIFTY": .40, "CASH": .60}
    assert abs(led["slots"][0]["value"] - 35000 / 3) < 50


# ---------------------------------------------------------------- Nifty / gold ratio switch (Kaeppel)
def _ratio_assets(nifty_m, gold_m, start="2020-01"):
    """Daily NIFTY / GOLD / CASH whose month-end closes are exactly the given monthly levels."""
    from global_assets import cash_series
    months = pd.period_range(start, periods=len(nifty_m), freq="M")
    idx = pd.bdate_range(months[0].start_time, months[-1].end_time.normalize())
    A = pd.DataFrame(index=idx, dtype=float)
    per = idx.to_period("M")
    A["NIFTY"] = [nifty_m[months.get_loc(p)] for p in per]
    A["GOLD"] = [gold_m[months.get_loc(p)] for p in per]
    A["CASH"] = cash_series(idx)
    return A


def test_gold_nifty_switch_follows_kaeppels_21_month_ema_one_month_late():
    import library
    label, source, market, fn = library.allocation_rules()["gold_nifty_switch"]
    assert "Kaeppel" in source and market == "Global assets (INR)"
    rng = np.random.default_rng(3)
    n = 60
    nifty = 100 * np.cumprod(1 + rng.normal(0.01, 0.06, n))
    gold = 100 * np.cumprod(1 + rng.normal(0.008, 0.05, n))
    M = library._monthly(_ratio_assets(nifty, gold))
    ratio = pd.Series(nifty / gold, index=M.index)
    ema = ratio.ewm(span=21, adjust=False).mean()                  # 21-month EMA of the Nifty / gold ratio
    seen = set()
    for t in range(len(M)):
        w = fn(M.iloc[: t + 1], t)
        if t < 21:                                                  # 21 months of ratio before the signal month, then the wait
            assert w is None, t
            continue
        want = {"NIFTY": 1.0} if ratio.iloc[t - 1] > ema.iloc[t - 1] else {"GOLD": 1.0}   # last month's reading: the wait
        assert w == want, (M.index[t], w)
        seen.add(next(iter(w)))
    assert seen == {"NIFTY", "GOLD"}                                # the random paths cross both ways


def test_gold_nifty_switch_never_reads_this_months_cross():
    import library
    fn = library.allocation_rules()["gold_nifty_switch"][3]
    nifty = np.r_[np.full(30, 100.0), 300.0]                        # the ratio jumps above its EMA only in the last month
    gold = np.full(31, 100.0)
    M = library._monthly(_ratio_assets(nifty, gold))
    assert fn(M, len(M) - 1) == {"GOLD": 1.0}                       # flat ratio = its EMA: not above, so gold
    M2 = library._monthly(_ratio_assets(np.r_[nifty, 300.0], np.r_[gold, 100.0]))
    assert fn(M2, len(M2) - 1) == {"NIFTY": 1.0}                    # a month later the cross counts


def test_gold_nifty_switch_is_in_the_library_report_and_the_selector_ledger():
    hist, nifty = make_long_history(years=3, n_stocks=40)
    import bt_report
    import selector_ledger as sl
    lib = bt_report.run(hist, nifty, CFG, demo=True).pop("_library")
    row = next(r for r in lib["strategies"] if r["id"] == "gold_nifty_switch")
    assert row["all"]["months"] > 12 and "Kaeppel" in row["source"]
    assert set(lib["current_allocations"]["gold_nifty_switch"]) <= {"NIFTY", "GOLD"}
    A = _sel_assets("2024-01-01", "2026-12-10")                    # Nifty grows faster than gold: ratio above its EMA
    led = {}
    for d in ("2026-12-08", "2026-12-10"):
        led = sl.step(led, _sel_lib("2026-11-30", ["gold_nifty_switch"]), A, _ts(d + " 14:00"), 35000)
    assert led["slots"][0]["weights"] == {"NIFTY": 1.0} and not led["slots"][0].get("untracked")


# ---------------------------------------------------------------- pairs trading in Nifty banks
def _pair_panel(n=420, shock=None, seed=7):
    """HDFCBANK follows ICICIBANK (cointegrated, beta 1.2 on logs) with a small stationary gap; SBIN is an
    independent random walk. `shock`: {day: extra log gap on HDFCBANK} to push the spread out and back."""
    from strategy import build_panel
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    lb = np.log(500) + np.cumsum(rng.normal(0, 0.01, n))
    gap = 0.004 * np.sin(np.arange(n)) + rng.normal(0, 0.0003, n)     # stationary and bounded: never 2σ by itself
    la = 0.3 + 1.2 * lb + gap
    for d, x in (shock or {}).items():
        la[d] += x
    ls = np.log(600) + np.cumsum(rng.normal(0, 0.012, n))
    rows = []
    for i, d in enumerate(idx):
        for s, l in (("HDFCBANK", la), ("ICICIBANK", lb), ("SBIN", ls)):
            c = float(np.exp(l[i]))
            rows.append({"date": d, "symbol": s, "open": c, "high": c, "low": c, "close": c,
                         "prev_close": float(np.exp(l[max(i - 1, 0)])), "volume": 1e6, "turnover_cr": 100.0})
    return build_panel(pd.DataFrame(rows))


def test_engle_granger_finds_a_cointegrated_pair_and_rejects_independent_walks():
    from library import PAIRS, engle_granger
    P = _pair_panel()
    L = np.log(P["C"].iloc[:252])
    eg = engle_granger(L["HDFCBANK"].values, L["ICICIBANK"].values)
    assert eg["t_stat"] < PAIRS["crit"] and abs(eg["beta"] - 1.2) < 0.1 and eg["sd"] > 0
    assert engle_granger(L["SBIN"].values, L["ICICIBANK"].values)["t_stat"] > PAIRS["crit"]
    assert PAIRS["formation"] == 252 and PAIRS["trading"] == 126 and PAIRS["entry_z"] == 2.0 and PAIRS["exit_z"] == 0.0


def test_pairs_enter_beyond_2_sigma_at_the_next_open_and_exit_when_the_spread_crosses_its_mean():
    from library import run_pairs
    # day 260: HDFCBANK jumps 8% rich vs ICICIBANK (≫ 2σ); day 270 the gap is gone (spread back through 0)
    shock = {d: 0.08 for d in range(260, 270)}
    P = _pair_panel(shock=shock)
    st = {}
    zero = dict(ZERO, bt_capital=35000)
    e = run_pairs(P, zero, ["HDFCBANK", "ICICIBANK", "SBIN"], 0, state=st)
    tr = st["trades"]
    assert tr, "the 2-sigma gap should open a trade"
    t = next(x for x in tr if x["entry_i"] == 261)                    # signal at the day-260 close, trade at 261's open
    assert t["short"] == "HDFCBANK" and t["long"] == "ICICIBANK"      # rich leg sold, cheap leg bought
    assert 270 <= t["exit_i"] <= 272 and t["pnl"] > 0                 # closed at the open after the spread crosses back
    assert not any(x["entry_i"] < 253 for x in tr)                    # nothing traded before the first formation
    assert all(p["a"] != "SBIN" and p["b"] != "SBIN" for p in st["pairs"])
    assert abs(e.iloc[0] - 35000) < 1e-6 and e.iloc[-1] > 35000


def test_pairs_close_everything_at_the_end_of_the_trading_period():
    from library import run_pairs
    shock = {d: 0.08 for d in range(370, 420)}                        # opens at day 371, never reverts
    P = _pair_panel(shock=shock)
    st = {}
    run_pairs(P, ZERO, ["HDFCBANK", "ICICIBANK", "SBIN"], 0, state=st)
    t = next(x for x in st["trades"] if x["entry_i"] == 371)
    assert t["exit_i"] == 378                                          # formed at day 251, period ends at 377 → next open


def test_pairs_have_no_look_ahead():
    from library import run_pairs
    P = _pair_panel(shock={d: 0.08 for d in range(260, 270)})
    Q = {k: v.copy() for k, v in P.items()}
    for k in ("O", "H", "L", "C"):
        Q[k].iloc[300:] *= 1.5
    a = run_pairs(P, ZERO, ["HDFCBANK", "ICICIBANK", "SBIN"], 0)
    b = run_pairs(Q, ZERO, ["HDFCBANK", "ICICIBANK", "SBIN"], 0)
    assert np.allclose(a.iloc[:300].values, b.iloc[:300].values)


def test_pairs_holdings_report_the_pairs_and_open_trades():
    from library import NIFTY_BANK, pairs_holdings, run_pairs
    assert len(NIFTY_BANK) == 14 and "YESBANK" in NIFTY_BANK and "UNIONBANK" in NIFTY_BANK
    P = _pair_panel(n=376, shock={d: 0.08 for d in range(366, 376)})   # ends before the day-377 re-formation
    st = {}
    run_pairs(P, ZERO, ["HDFCBANK", "ICICIBANK", "SBIN"], 0, state=st)
    h = pairs_holdings(P, st)
    assert h["kind"] == "pairs" and h["slots"] == 5 and h["as_of"] == P["C"].index[-1].date().isoformat()
    assert [(p["a"], p["b"]) for p in h["pairs"]] == [("HDFCBANK", "ICICIBANK")]
    assert len(h["hold"]) == 1 and h["hold"][0]["short"] == "HDFCBANK" and h["hold"][0]["z"] > 2
    assert h["formed_on"] == P["C"].index[251].date().isoformat()


def test_pairs_strategy_is_in_the_library_report():
    from library import NIFTY_BANK
    hist, nifty = make_long_history(years=3, n_stocks=40)
    ren = {f"LNG{i + 1:03d}": b for i, b in enumerate(NIFTY_BANK)}
    hist = hist.assign(symbol=hist["symbol"].replace(ren))
    import bt_report
    lib = bt_report.run(hist, nifty, CFG, demo=True).pop("_library")
    row = next(r for r in lib["strategies"] if r["id"] == "pairs_banks")
    assert row["market"] == "Indian stocks – pairs" and "Gatev" in row["source"] and row["all"]["months"] > 12
    h = lib["current_holdings"]["pairs_banks"]
    assert h["kind"] == "pairs" and h["formed_on"] and all(p["a"] in NIFTY_BANK for p in h["pairs"])
    html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert 'x.kind === "pairs"' in html                                 # the Library tab knows how to show it


def _pair_stocks(shock=None, start="2025-09-01", end="2027-07-30", seed=7):
    """Scan-style closes (date × symbol): HDFCBANK follows ICICIBANK (cointegrated, beta 1.2 on logs), SBIN wanders.
    `shock`: {(first, last): extra log gap on HDFCBANK for those closes}."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)
    lb = np.log(500) + np.cumsum(rng.normal(0, 0.01, n))
    la = 0.3 + 1.2 * lb + 0.004 * np.sin(np.arange(n)) + rng.normal(0, 0.0003, n)
    for (a, b), x in (shock or {}).items():
        la[(idx >= a) & (idx <= b)] += x
    ls = np.log(600) + np.cumsum(rng.normal(0, 0.012, n))
    return pd.DataFrame({"HDFCBANK": np.exp(la), "ICICIBANK": np.exp(lb), "SBIN": np.exp(ls)}, index=idx)


def _pairs_run(S, days, lib, led=None, A=None):
    import selector_ledger as sl
    A = _sel_assets(end="2027-07-30") if A is None else A
    led, seen = led or {}, {}
    for d in days:
        led = sl.step(led, lib, A, _ts(f"{pd.Timestamp(d):%Y-%m-%d} 14:00"), 35000, stocks=S)
        if led["slots"]:
            seen[led["last_date"]] = copy.deepcopy(led["slots"][0])
    return led, seen


def test_selector_ledger_follows_the_bank_pairs_strategy():
    import selector_ledger as sl
    from library import PAIRS
    S = _pair_stocks({("2026-12-15", "2026-12-28"): 0.08})             # HDFCBANK 8% rich for two weeks, then back
    lib = _sel_lib("2026-11-30", ["pairs_banks", "bh_nifty"])
    led, seen = _pairs_run(S, pd.bdate_range("2026-12-08", "2027-01-08"), lib)
    s0 = seen["2026-12-09"]                                             # taken up at the 9 Dec close, pairs formed there
    assert s0["id"] == "pairs_banks" and not s0.get("untracked") and list(s0["hold"]) == ["CASH"]
    pr = s0["pairs"]
    assert pr["formed"] == "2026-12-09" and [(p["a"], p["b"]) for p in pr["list"]] == [("HDFCBANK", "ICICIBANK")]
    assert pr["slots"] == PAIRS["slots"] and pr["open"] == []
    assert seen["2026-12-15"]["pairs"]["orders"]["open"]                # 15 Dec close: z > 2 → open at the next close
    s = seen["2026-12-16"]
    t = s["pairs"]["open"][0]
    assert (t["long"], t["short"], t["since"]) == ("ICICIBANK", "HDFCBANK", "2026-12-16") and t["z_entry"] > 2
    assert s["hold"]["STK:HDFCBANK"]["units"] < 0 < s["hold"]["STK:ICICIBANK"]["units"]
    assert s["stocks"] == ["HDFCBANK", "ICICIBANK"]
    v = seen["2026-12-15"]["value"]
    assert abs(s["value"] - v * (1 - sl.ASSET_COST / PAIRS["slots"])) < v * 2e-4    # 0.2% on the two legs of a fifth
    closed = [d for d, x in seen.items() if d > "2026-12-16" and not x["pairs"]["open"]]
    assert closed and "2026-12-30" <= closed[0] <= "2027-01-05"         # out at the close after the spread is back
    end = seen[closed[0]]
    assert list(end["hold"]) == ["CASH"] and end["stocks"] == []
    cash_only = v * A_cash_ratio(closed[0], "2026-12-15")
    assert end["value"] > cash_only                                     # the 8% gap closing paid for both legs' costs
    html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert "s.pairs ? pairsSlotHtml(s, val)" in html                    # the Library tab shows the slot's pairs


def A_cash_ratio(d1, d0):
    A = _sel_assets(end="2027-07-30")
    return float(A["CASH"][d1] / A["CASH"][d0])


def test_selector_ledger_pairs_slot_re_forms_after_six_months_and_survives_a_re_pick():
    from library import PAIRS
    S = _pair_stocks({("2026-12-15", "2027-07-30"): 0.08})             # the gap never closes
    nov = _sel_lib("2026-11-30", ["pairs_banks"])
    led, seen = _pairs_run(S, pd.bdate_range("2026-12-08", "2026-12-31"), nov)
    assert led["slots"][0]["pairs"]["open"]
    kept, _ = _pairs_run(S, pd.bdate_range("2027-01-01", "2027-01-06"), None, led=copy.deepcopy(led), )
    dec = _sel_lib("2026-12-31", ["pairs_banks"])
    led, _ = _pairs_run(S, pd.bdate_range("2027-01-01", "2027-01-06"), dec, led=led)
    assert led["month"] == "2026-12-31"
    t0, t1 = kept["slots"][0]["pairs"]["open"], led["slots"][0]["pairs"]["open"]
    assert t1 and t1[0]["since"] == t0[0]["since"]                      # same trade, not closed and re-opened
    assert abs(led["equity"] - kept["equity"]) < .05                    # no sell-and-rebuy cost
    led, seen = _pairs_run(S, pd.bdate_range("2027-01-07", "2027-06-30"), dec, led=led)
    sessions = list(S.index[S.index >= "2026-12-09"])
    reform = sessions[PAIRS["trading"]].date().isoformat()             # 126 sessions after the 9 Dec formation
    assert seen[reform]["pairs"]["formed"] == reform and seen[reform]["pairs"]["orders"]["close"]
    nxt = sessions[PAIRS["trading"] + 1].date().isoformat()
    assert all(x["since"] > reform for x in seen[nxt]["pairs"]["open"])  # the old trade was closed at the next close


def test_long_history_finishes_last_years_final_week():
    """Found 2026-12-31: the backtest ran at 00:00 IST on 1 Jan, so 2026 counted as a past year, and a year whose
    file reached 24 Dec was treated as complete: the sessions of 28–31 Dec 2026 would never have been downloaded.
    A past year is now topped up to 31 Dec once (then marked done, so holidays aren't re-asked every week)."""
    import datetime as dt
    import tempfile
    from bt_data import load_long
    asked = []

    class Fake:
        def bhavcopy(self, d):
            asked.append(d)
            if d.weekday() >= 5 or d == dt.date(2026, 12, 25):
                return None
            return pd.DataFrame({"date": [pd.Timestamp(d)], "symbol": ["A"], "open": [1.0], "high": [1.0],
                                 "low": [1.0], "close": [1.0], "prev_close": [1.0], "volume": [1.0],
                                 "turnover_cr": [1.0]})

        def nifty_close(self, d):
            return 100.0
    with tempfile.TemporaryDirectory() as t:
        cache = Path(t)
        days = [d for d in pd.bdate_range("2026-12-01", "2026-12-24") if d.date() != dt.date(2026, 12, 25)]
        pd.DataFrame({"date": days, "symbol": "A", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                      "prev_close": 1.0, "volume": 1.0, "turnover_cr": 1.0}).to_parquet(cache / "eq_2026.parquet")
        hist, _ = load_long(Fake(), 2026, cache, dt.date(2027, 1, 1))
        got = set(pd.to_datetime(hist["date"]).dt.date)
        assert {dt.date(2026, 12, 28), dt.date(2026, 12, 31)} <= got, sorted(got)[-3:]
        asked.clear()
        load_long(Fake(), 2026, cache, dt.date(2027, 1, 8))
        assert not [d for d in asked if d.year == 2026]                       # done: not re-asked


if __name__ == "__main__":  # noqa
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
