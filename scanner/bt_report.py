"""Backtest report: baseline vs regime-adaptive, in-sample vs out-of-sample, robustness, verdict.

  python scanner/bt_report.py           # real NSE data (GitHub Actions; first run downloads ~10 years)
  python scanner/bt_report.py --demo    # synthetic data, no network
Writes docs/data/backtest.json, which the app's Strategy Lab tab shows.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest import (group_stats, metrics, portfolio_metrics, run_backtest,  # noqa: E402
                      run_momentum_portfolio, slice_metrics, yearly_returns)
from strategy import build_panel, features  # noqa: E402
import jsonsafe  # noqa: E402

OUT = ROOT / "docs" / "data" / "backtest.json"
LIB = ROOT / "docs" / "data" / "library.json"
MF = ROOT / "docs" / "data" / "mf.json"
LONG = ROOT / "data_cache" / "long"
IST = ZoneInfo("Asia/Kolkata")

LABELS = {"baseline": "Current funnel (baseline)", "adaptive": "Regime-adaptive momentum"}

ROBUSTNESS = [
    ("Volume surge 1.3×", {"vol_mult": 1.3}),
    ("Volume surge 1.8×", {"vol_mult": 1.8}),
    ("Max stop 2 ATR", {"atr_stop_max": 2.0}),
    ("Momentum top 30%", {"mom_pct_green": 0.7, "mom_pct_amber": 0.85}),
    ("Risk 0.75% per trade", {"risk_pct": 0.0075}),
]


def has_edge(oos: dict, ins: dict, cfg: dict) -> bool:
    return bool(oos.get("trades", 0) >= cfg["edge_min_trades"]
                and (oos.get("avg_r") or 0) >= cfg["edge_min_avg_r"]
                and (oos.get("profit_factor") or 0) >= cfg["edge_min_pf_oos"]
                and (ins.get("profit_factor") or 0) >= cfg["edge_min_pf_is"])


def verdict(rep: dict, cfg: dict) -> dict:
    b, a = rep["strategies"]["baseline"], rep["strategies"]["adaptive"]
    eb = has_edge(b["out_of_sample"], b["in_sample"], cfg)
    ea = has_edge(a["out_of_sample"], a["in_sample"], cfg)
    robust_ok = sum(1 for r in rep["robustness"] if (r.get("profit_factor") or 0) >= cfg["edge_min_pf_is"])
    robust = robust_ok >= len(rep["robustness"]) - 1
    lines = []
    if ea and robust and (not eb or (a["out_of_sample"]["avg_r"] >= b["out_of_sample"]["avg_r"]
                                     and a["out_of_sample"]["max_drawdown_pct"] >= b["out_of_sample"]["max_drawdown_pct"])):
        choice = "adaptive"
        lines.append("Regime-adaptive momentum held its edge on years it was not designed on, with a smaller "
                     "or equal drawdown, and survived the robustness checks. Switch the live scanner to it.")
    elif eb:
        choice = "baseline"
        lines.append("The current funnel shows the more reliable edge out of sample. Keep it live.")
        if ea and not robust:
            lines.append("The adaptive version looked good but broke when its settings were nudged – a sign of luck.")
    else:
        choice = "none"
        lines.append("Neither strategy cleared the bar on unseen years. Do not trade real money with them; "
                     "keep paper trading, or put the money in a Nifty index fund until a version passes.")
    lines.append(f"Robustness: {robust_ok} of {len(rep['robustness'])} setting changes kept a profit factor "
                 f"≥ {cfg['edge_min_pf_is']}.")
    return {"recommended": choice, "baseline_has_edge": eb, "adaptive_has_edge": ea,
            "robust": robust, "summary": lines}


# Research queue item (a). Fixed, textbook settings – the midpoint of the 10–20 range asked for and
# the index's 200-stock universe. Not tuned. Never used by the live scanner.
MOMPORT = {"n_hold": 15, "universe": 200}


def research_momentum_portfolio(P: dict, f: dict, cfg: dict, n: pd.Series, split, rid: str = "a_momentum_portfolio",
                                label: str | None = None, extra: dict | None = None, notes: list | None = None) -> dict:
    t1 = time.time()
    extra = extra or {}
    res = run_momentum_portfolio(P, f, cfg, **MOMPORT, **extra)
    e = res.equity
    ne = n.reindex(e.index).ffill() / n.reindex(e.index).ffill().iloc[0] * cfg["bt_capital"]
    def side(s, t, a=None, b=None):
        m = pd.Series(True, index=ne.index)
        if a is not None:
            m &= ne.index >= pd.Timestamp(a)
        if b is not None:
            m &= ne.index < pd.Timestamp(b)
        nm = metrics(ne[m], None)
        nm.pop("trades", None)
        sm = portfolio_metrics(s, t, a, b)
        sm["time_in_market_pct"] = round(float((res.exposure[m] > 0).mean() * 100), 1) if m.any() else None
        return {"strategy": sm, "nifty": nm}

    ins, oos = side(e, res.trades, None, split), side(e, res.trades, split, None)
    beat = lambda x: (x["strategy"].get("cagr_pct") or -99) > (x["nifty"].get("cagr_pct") or 99)
    out = {
        "id": rid,
        "label": label or f"Monthly top-{MOMPORT['n_hold']} momentum portfolio (Nifty200 Momentum style)",
        "status": "test only – not used live",
        "settings": {**MOMPORT, **extra, "rebalance": "monthly", "weighting": "equal at entry",
                     "universe_note": "200 most-traded stocks (no point-in-time market caps available)"},
        "all": side(e, res.trades),
        "in_sample": ins, "out_of_sample": oos,
        "beats_nifty_in_sample": beat(ins), "beats_nifty_out_of_sample": beat(oos),
        "yearly": yearly_returns(e), "nifty_yearly": yearly_returns(ne),
        "equity": {d.date().isoformat(): round(v) for d, v in e.resample("W").last().dropna().items()},
        "notes": ["Nifty here is the price index (no dividends), which understates buy-and-hold by about 1–1.5% a year."]
                 + (notes or ["Always invested: no market filter and no stop-losses, so drawdowns follow the market."]),
    }
    print(f"research {rid}: IS {ins} | OOS {oos} ({time.time() - t1:.0f}s)")
    return out


# Research a2: same portfolio, out of the market (cash / liquid fund) while Nifty is below its 200-day
# average at month end. 200 days and monthly checks are the textbook values; the 6% liquid-fund yield is
# a round stand-in for Indian liquid funds, not fitted. A 0%-cash run is reported alongside.
MOMFILTER_YIELD = 0.06


def research_market_filter(P: dict, f: dict, cfg: dict, n: pd.Series, split) -> dict:
    out = research_momentum_portfolio(
        P, f, cfg, n, split, rid="a2_momentum_market_filter",
        label=f"Monthly top-{MOMPORT['n_hold']} momentum + market filter (cash when Nifty < 200-day average)",
        extra={"market_filter": True, "cash_yield": MOMFILTER_YIELD},
        notes=[f"Checked at each month end: Nifty below its 200-day average → sell all, hold a liquid fund "
               f"(assumed {MOMFILTER_YIELD*100:.0f}%/yr, before tax) for the month.",
               "No stop-losses inside the month, so a fast crash can still hurt before the next check."])
    zero = research_momentum_portfolio(P, f, cfg, n, split, rid="a2_zero_cash",
                                       extra={"market_filter": True, "cash_yield": 0.0}, notes=["idle cash"])
    out["idle_cash_variant"] = {k: zero[k]["strategy"] for k in ("all", "in_sample", "out_of_sample")}
    return out


# Research b: the same funnels, breakouts only (pullbacks switched off). Every other setting unchanged.
def research_breakout_only(P: dict, f: dict, cfg: dict, n: pd.Series, split) -> dict:
    t1 = time.time()
    c2 = dict(cfg, breakout_only=True)
    out = {"id": "b_breakout_only", "label": "Breakouts only, no pullbacks (baseline and adaptive funnels)",
           "status": "test only – not used live", "settings": {"breakout_only": True, "other_settings": "unchanged"},
           "variants": {}}
    for name in ("baseline", "adaptive"):
        res = run_backtest(P, f, c2, name)
        e = res.equity
        ne = n.reindex(e.index).ffill() / n.reindex(e.index).ffill().iloc[0] * cfg["bt_capital"]
        def nif(a=None, b=None):
            m = pd.Series(True, index=ne.index)
            if a is not None:
                m &= ne.index >= pd.Timestamp(a)
            if b is not None:
                m &= ne.index < pd.Timestamp(b)
            nm = metrics(ne[m], None)
            nm.pop("trades", None)
            return nm
        ins, oos = slice_metrics(res, end=split), slice_metrics(res, start=split)
        out["variants"][name] = {
            "label": LABELS[name] + " – breakouts only",
            "all": metrics(e, res.trades),
            "in_sample": {"strategy": ins, "nifty": nif(None, split)},
            "out_of_sample": {"strategy": oos, "nifty": nif(split, None)},
            "has_edge": has_edge(oos, ins, cfg),
            "yearly": yearly_returns(e),
            "by_exit": group_stats(res.trades, "reason"),
        }
        print(f"research b {name}: IS {ins} | OOS {oos}")
    out["in_sample"] = out["variants"]["baseline"]["in_sample"]
    out["out_of_sample"] = out["variants"]["baseline"]["out_of_sample"]
    out["notes"] = ["Breakouts were only about 10% of trades in the full funnels, so samples are small – "
                    "treat any result as weak evidence.",
                    "Removing pullbacks frees position slots, so some breakouts appear here that the full "
                    "funnel skipped for lack of room."]
    print(f"research b done ({time.time() - t1:.0f}s)")
    return out


# Research c: same funnels and entries; once a trade is +1R it exits on a close below the 50-day average
# instead of below the prior 20-day low (a wider trail to let winners run). Every other setting unchanged.
def research_wide_trail(P: dict, f: dict, cfg: dict, n: pd.Series, split) -> dict:
    t1 = time.time()
    c2 = dict(cfg, trail_exit="sma50")
    out = {"id": "c_wide_trail_sma50", "label": "Wider trailing exit: close below the 50-day average (baseline and adaptive funnels)",
           "status": "test only – not used live",
           "settings": {"trail_exit": "close below 50-day average (was: close below prior 20-day low)",
                        "trail_starts": "after +1R, unchanged", "other_settings": "unchanged"},
           "variants": {}}
    for name in ("baseline", "adaptive"):
        res = run_backtest(P, f, c2, name)
        e = res.equity
        ne = n.reindex(e.index).ffill() / n.reindex(e.index).ffill().iloc[0] * cfg["bt_capital"]
        def nif(a=None, b=None):
            m = pd.Series(True, index=ne.index)
            if a is not None:
                m &= ne.index >= pd.Timestamp(a)
            if b is not None:
                m &= ne.index < pd.Timestamp(b)
            nm = metrics(ne[m], None)
            nm.pop("trades", None)
            return nm
        ins, oos = slice_metrics(res, end=split), slice_metrics(res, start=split)
        out["variants"][name] = {
            "label": LABELS[name] + " – 50-day trail",
            "all": metrics(e, res.trades),
            "in_sample": {"strategy": ins, "nifty": nif(None, split)},
            "out_of_sample": {"strategy": oos, "nifty": nif(split, None)},
            "has_edge": has_edge(oos, ins, cfg),
            "yearly": yearly_returns(e),
            "by_exit": group_stats(res.trades, "reason"),
        }
        print(f"research c {name}: IS {ins} | OOS {oos}")
    out["in_sample"] = out["variants"]["baseline"]["in_sample"]
    out["out_of_sample"] = out["variants"]["baseline"]["out_of_sample"]
    out["notes"] = ["The 50-day level was taken from the research queue as written, not searched for; "
                    "no other trail length was tried.",
                    "Holding winners longer ties up position slots, so the funnel takes fewer new trades."]
    print(f"research c done ({time.time() - t1:.0f}s)")
    return out


def research_slots_and_swap(P: dict, f: dict, cfg: dict, n: pd.Series, split) -> dict:
    """Research e (asked for on 10 Dec 2026): would more slots, or swapping a stale holding for a new signal,
    have helped the live baseline funnel? Rules written down before the test; nothing tuned; never live."""
    from backtest import SWAP_MAX_MFE, SWAP_MIN_DAYS
    t1 = time.time()
    out = {"id": "e_slots_and_swap", "label": "More slots, or swap a stale holding for a new signal (baseline funnel)",
           "status": "test only – not used live",
           "settings": {"five_slots": "up to 5 positions instead of 3; 1% risk a trade and the 2.5% total-risk cap unchanged",
                        "swap": f"3 positions; when all are full and a new signal appears, sell the holding that has been held "
                                f"≥{SWAP_MIN_DAYS} trading days and never reached +{SWAP_MAX_MFE}R (lowest best-so-far first) at the "
                                "next open – only if the new signal's buy fills at that open; one swap a day"},
           "variants": {}}
    for key, label, over in [("current", "Current rule: 3 positions (reference)", {}),
                             ("five_slots", "Up to 5 positions", {"max_positions": 5}),
                             ("swap", "3 positions + swap a stale holding", {"swap_stale": True})]:
        res = run_backtest(P, f, dict(cfg, **over), "baseline")
        e = res.equity
        ne = n.reindex(e.index).ffill() / n.reindex(e.index).ffill().iloc[0] * cfg["bt_capital"]

        def nif(a=None, b=None):
            m = pd.Series(True, index=ne.index)
            if a is not None:
                m &= ne.index >= pd.Timestamp(a)
            if b is not None:
                m &= ne.index < pd.Timestamp(b)
            nm = metrics(ne[m], None)
            nm.pop("trades", None)
            return nm
        ins, oos = slice_metrics(res, end=split), slice_metrics(res, start=split)
        t = res.trades
        out["variants"][key] = {
            "label": label, "all": metrics(e, t),
            "in_sample": {"strategy": ins, "nifty": nif(None, split)},
            "out_of_sample": {"strategy": oos, "nifty": nif(split, None)},
            "has_edge": has_edge(oos, ins, cfg), "yearly": yearly_returns(e), "by_exit": group_stats(t, "reason"),
            "swaps": int((t["reason"] == "swap").sum()) if len(t) else 0,
        }
        print(f"research e {key}: IS {ins} | OOS {oos} | swaps {out['variants'][key]['swaps']}")
    out["in_sample"] = out["variants"]["current"]["in_sample"]
    out["out_of_sample"] = out["variants"]["current"]["out_of_sample"]
    out["notes"] = ["Each swap pays costs twice (sell + buy, about 0.4% plus ₹16) – it has to beat that to help.",
                    "The 5-day / 0.5R definition of 'stale' was fixed before running; no other values were tried.",
                    "With 5 slots the 2.5% total-risk cap still applies, so a 4th or 5th trade often only fits once "
                    "earlier ones have moved their stops up to entry."]
    print(f"research e done ({time.time() - t1:.0f}s)")
    return out


# Research d: order-block first retest on daily candles (rules fixed in orderblock.py from what
# order-block.com publishes; nothing tuned). Runs through the same portfolio engine and exits as the
# baseline, plus a plain "does the zone hold?" study of every signal.
def zone_hold_study(P: dict, f: dict, cfg: dict, split, start_i: int, horizon: int = 20) -> dict:
    """Every first-retest signal (no market filter, no position limits): buy the next open, then see
    which comes first within `horizon` days – the stop (zone bottom − buffer) or R1 (high since the
    break). Same-day touches of both count as the stop. R is measured from the actual open."""
    O, H, L = P["O"].values, P["H"].values, P["L"].values
    sig = f["ob_sig"].values
    bot, tgt = f["ob_bot"].values, f["ob_tgt"].values
    dates = P["C"].index
    T = len(dates)
    rows = []
    for i, j in zip(*np.nonzero(sig)):
        if i < start_i or i + 1 >= T:
            continue
        o, stop, t = O[i + 1, j], bot[i, j] * (1 - cfg["stop_buffer"]), tgt[i, j]
        if not (o > stop > 0) or not (t > o):
            continue
        R = o - stop
        out, r = "open", None
        for d in range(i + 1, min(T, i + 1 + horizon)):
            if L[d, j] <= stop:
                out, r = "stop", (min(O[d, j], stop) - o) / R if d > i + 1 else -1.0
                break
            if H[d, j] >= t:
                out, r = "R1", (t - o) / R
                break
        if r is None:
            last = P["C"].values[min(T - 1, i + horizon), j]
            r = (last - o) / R if last > 0 else 0.0
        rows.append((dates[i], out, r, (t - o) / R))
    if not rows:
        return {}
    df = pd.DataFrame(rows, columns=["date", "out", "r", "rr"])

    def summ(x):
        if not len(x):
            return {}
        return {"signals": int(len(x)), "r1_first_pct": round(float((x["out"] == "R1").mean() * 100), 1),
                "stop_first_pct": round(float((x["out"] == "stop").mean() * 100), 1),
                "neither_pct": round(float((x["out"] == "open").mean() * 100), 1),
                "avg_r": round(float(x["r"].mean()), 3), "median_rr_offered": round(float(x["rr"].median()), 2),
                "breakeven_hit_pct": round(float(100 / (1 + x["rr"].median())), 1)}
    return {"horizon_days": horizon, "all": summ(df), "in_sample": summ(df[df["date"] < split]),
            "out_of_sample": summ(df[df["date"] >= split]),
            "note": "Before costs. Breakeven hit rate = the share of R1-first trades needed to break even at the "
                    "median R:R offered; a zone 'works' only if R1-first is clearly above it."}


def research_order_block(P: dict, f: dict, cfg: dict, n: pd.Series, split) -> dict:
    t1 = time.time()
    from orderblock import OB, compute
    ob = compute(P, f, cfg)
    f2 = {**f, **{k: v for k, v in ob.items() if k != "zones"}}
    print(f"order blocks computed ({time.time() - t1:.0f}s): {int(ob['ob_sig'].values.sum())} first-retest signals")
    res = run_backtest(P, f2, cfg, "orderblock")
    e = res.equity
    ne = n.reindex(e.index).ffill() / n.reindex(e.index).ffill().iloc[0] * cfg["bt_capital"]

    def nif(a=None, b=None):
        m = pd.Series(True, index=ne.index)
        if a is not None:
            m &= ne.index >= pd.Timestamp(a)
        if b is not None:
            m &= ne.index < pd.Timestamp(b)
        nm = metrics(ne[m], None)
        nm.pop("trades", None)
        return nm
    ins, oos = slice_metrics(res, end=split), slice_metrics(res, start=split)
    v = {"label": "Order-block first retest (daily)", "all": metrics(e, res.trades),
         "in_sample": {"strategy": ins, "nifty": nif(None, split)},
         "out_of_sample": {"strategy": oos, "nifty": nif(split, None)},
         "has_edge": has_edge(oos, ins, cfg), "yearly": yearly_returns(e),
         "by_exit": group_stats(res.trades, "reason"),
         "equity": {d.date().isoformat(): round(x) for d, x in e.resample("W").last().dropna().items()},
         "recent_trades": res.trades.tail(15).to_dict("records") if len(res.trades) else []}
    out = {"id": "d_order_block", "label": "Order-block first retest on daily candles (order-block.com rules)",
           "status": "test only – not used live",
           "settings": {**OB, "entry": "first return into the zone without a close below it; buy next open",
                        "stop": "zone bottom − 0.5%", "filters": "Nifty > 50 DMA, close > 50-day average, stop 1.5–8%",
                        "exits": "same as baseline (breakeven at +1R, half at +2R, trail on 20-day low, 15-day time stop)",
                        "ranking": "R:R to the high since the break"},
           "variants": {"orderblock": v},
           "in_sample": v["in_sample"], "out_of_sample": v["out_of_sample"],
           "zone_hold": zone_hold_study(P, f2, cfg, split, cfg["bt_warmup"]),
           "notes": ["order-block.com uses 5-minute candles for intraday trades; free data only allows daily "
                     "candles, so this tests the same rules on swing trades.",
                     "Rules were written down from the site before this test and were not adjusted afterwards.",
                     "Long only – bearish zones appear in the app but can't be traded in a cash account."]}
    print(f"research d: IS {ins} | OOS {oos} | zone hold {out['zone_hold'].get('out_of_sample')} ({time.time() - t1:.0f}s)")
    return out


def run_library(P: dict, f: dict, cfg: dict, nifty: pd.Series, split, demo: bool) -> dict | None:
    """Strategy library + walk-forward selector → docs/data/library.json (research and paper only)."""
    t1 = time.time()
    try:
        import library
        from global_assets import demo_assets, fetch
        assets = demo_assets() if demo else fetch(cache=LONG / "global.csv")
        if not demo and assets is not None:
            try:   # Nifty 50 month-end P/E from NSE's daily index files, for the valuation-timing strategy
                from nse import NSE
                from valuation import nifty_pe_history, with_pe
                pe = nifty_pe_history(NSE(), LONG / "nifty_pe.csv", start="2012-01", today=pd.Timestamp.now(tz=IST).tz_localize(None))
                print(f"Nifty P/E: {len(pe)} month ends, {pe.index[0].date() if len(pe) else '-'} → {pe.index[-1].date() if len(pe) else '-'}")
                assets = with_pe(assets, pe)
            except Exception as e:
                print("Nifty P/E unavailable:", type(e).__name__, e)
        if assets is not None and "NIFTY" in assets and assets["NIFTY"].notna().sum() > 500:
            nifty_long = assets["NIFTY"].dropna()
        else:
            nifty_long = nifty
        lib = library.build(P, f, cfg, nifty_long, assets, split)
        try:
            mf = json.loads(MF.read_text()) if MF.exists() else None
        except ValueError:
            mf = None
        lib.update({"generated_at": dt.datetime.now(IST).isoformat(timespec="minutes"), "demo": demo,
                    "assets_ok": assets is not None, "asset_funds": library.asset_funds(mf)})
        print(f"library built ({time.time() - t1:.0f}s)")
        return lib
    except Exception:
        import traceback
        traceback.print_exc()
        return None


def run(hist: pd.DataFrame, nifty: pd.Series, cfg: dict, demo: bool, exclude: set | None = None) -> dict:
    t0 = time.time()
    if exclude:
        hist = hist[~hist["symbol"].isin(exclude)]
        print(f"Excluded {len(exclude)} funds/ETFs from the universe")
    P = build_panel(hist)
    f = features(P, nifty, cfg)
    dates = P["C"].index
    split = pd.Timestamp(cfg["bt_oos_start"]) if not demo else dates[int(len(dates) * 0.55)]
    print(f"Panel {P['C'].shape} in {time.time() - t0:.0f}s; out-of-sample from {split.date()}")

    rep = {"generated_at": dt.datetime.now(IST).isoformat(timespec="minutes"), "demo": demo,
           "data": {"start": dates[0].date().isoformat(), "end": dates[-1].date().isoformat(),
                    "symbols": int(P["C"].shape[1]), "trading_days": int(len(dates))},
           "oos_start": split.date().isoformat(), "capital": cfg["bt_capital"],
           "assumptions": [
               f"Starting capital ₹{cfg['bt_capital']:,}; whole shares; no leverage.",
               "Signals on the close, bought at the next open; skipped if the open gaps more than "
               f"{cfg['gap_tolerance']*100:.0f}% above.",
               f"Costs {cfg['cost_per_side']*100:.2f}% + slippage {cfg['slippage_per_side']*100:.2f}% per side, "
               f"plus ₹{cfg['dp_charge']} per sale.",
               "Prices adjusted for splits and bonuses; delisted stocks included (no survivorship bias).",
               "ETFs and liquid/gold/index funds excluded – only company shares are traded.",
               f"Stops must be {cfg.get('min_stop_pct', 0)*100:.1f}–{cfg['max_stop_pct']*100:.0f}% from entry "
               "(tighter stops are eaten by charges).",
               "Fundamentals, results dates and ASM/GSM lists are NOT applied – no point-in-time history "
               "is freely available. Live picks get these extra filters, so live results may differ.",
               "Settings are fixed, textbook values – nothing was tuned to this data.",
           ],
           "strategies": {}}
    for name in ("baseline", "adaptive"):
        t1 = time.time()
        res = run_backtest(P, f, cfg, name)
        e = res.equity
        rep["strategies"][name] = {
            "label": LABELS[name],
            "all": metrics(e, res.trades),
            "in_sample": slice_metrics(res, end=split),
            "out_of_sample": slice_metrics(res, start=split),
            "yearly": yearly_returns(e),
            "by_regime": group_stats(res.trades, "regime"),
            "by_setup": group_stats(res.trades, "setup"),
            "by_exit": group_stats(res.trades, "reason"),
            "equity": {d.date().isoformat(): round(v) for d, v in e.resample("W").last().dropna().items()},
            "recent_trades": res.trades.tail(25).to_dict("records") if len(res.trades) else [],
        }
        print(f"{name}: {rep['strategies'][name]['all']} ({time.time() - t1:.0f}s)")
        if name == "adaptive":
            rep["regime_share"] = {k: round(v * 100, 1) for k, v in res.regimes.value_counts(normalize=True).items()}
            first = e.index[0]

    n = nifty.reindex(dates).ffill()
    n = n[n.index >= first]
    rep["nifty"] = {
        "equity": {d.date().isoformat(): round(v / n.iloc[0] * cfg["bt_capital"])
                   for d, v in n.resample("W").last().dropna().items()},
        "all": {**metrics(n / n.iloc[0] * cfg["bt_capital"], None), "trades": None},
        "yearly": yearly_returns(n),
    }

    rep["research_all"] = [research_momentum_portfolio(P, f, cfg, n, split),
                           research_market_filter(P, f, cfg, n, split),
                           research_breakout_only(P, f, cfg, n, split),
                           research_wide_trail(P, f, cfg, n, split),
                           research_order_block(P, f, cfg, n, split),
                           research_slots_and_swap(P, f, cfg, n, split)]
    rep["research"] = rep["research_all"][-1]          # the latest idea
    t2 = time.time()
    from bt_factors import factor_study
    rep["factor_study"] = factor_study(P, f, cfg, split, cfg["bt_warmup"])
    print("factor study:", rep["factor_study"]["summary"], f"({time.time() - t2:.0f}s)")

    rob = []
    for label, over in ROBUSTNESS:
        c2 = dict(cfg, **over)          # these settings only affect signals, so features are reused
        res = run_backtest(P, f, c2, "adaptive")
        m = metrics(res.equity, res.trades)
        rob.append({"label": label, **{k: m.get(k) for k in ("cagr_pct", "max_drawdown_pct", "win_rate_pct",
                                                               "avg_r", "profit_factor", "trades")}})
        print("robustness", label, rob[-1])
    rep["robustness"] = rob
    rep["verdict"] = verdict(rep, cfg)
    print("Verdict:", rep["verdict"])
    lib = run_library(P, f, cfg, nifty, split, demo)
    rep["_library"] = lib
    if lib:
        rep["library_summary"] = {"n_strategies": lib["n_strategies"], "selector_oos": lib["selector"]["out_of_sample"],
                                  "nifty_oos": lib["nifty"]["out_of_sample"], "beats_nifty_oos": lib["selector"]["beats_nifty_oos"]}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    cfg = json.loads((ROOT / "scanner" / "config.json").read_text())
    if args.demo:
        from demo import make_long_history
        hist, nifty = make_long_history()
    else:
        from bt_data import liquid_subset, load_long
        from nse import NSE
        hist, nifty = load_long(NSE(), cfg["bt_start_year"], LONG, dt.datetime.now(IST).date())
        from corp_actions import with_listed_actions
        hist = with_listed_actions(NSE(), hist, ROOT / "docs" / "data" / "corporate_actions.json",
                                   dt.datetime.now(IST).date())
        hist = liquid_subset(hist, cfg["min_turnover_cr"])
    exclude = None
    if not args.demo:
        from nse import NSE as _N, is_fund
        exclude = {s for s in hist["symbol"].unique() if is_fund(s)} | _N().etf_symbols()
    rep = run(hist, nifty, cfg, args.demo, exclude)
    lib = rep.pop("_library", None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if lib:
        jsonsafe.write(LIB, lib, indent=1)
        print(f"Wrote {LIB}")
    jsonsafe.write(OUT, rep, indent=1)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
