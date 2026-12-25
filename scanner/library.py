"""Strategy library + walk-forward selector (research and paper only – never live picks, never real orders).

Every strategy here is a published, well-known rule with its textbook settings. None was tuned to this data.
Each one is reduced to a month-end equity curve in rupees, net of costs, so they can be compared and blended:

  Indian stocks – swing      the app's own funnels (baseline, adaptive, breakouts only, order blocks)
  Indian stocks – rules      Turtle breakout, Donchian 20/10, golden cross, MACD(12,26,9), ADX(14) trend,
                             Keltner channel, IBS reversion, RSI-2, Bollinger reversion, NR7 breakout
                             (equal-weight slots, buy next open, exit next open when the exit rule fires)
  Indian stocks – pairs      cointegrated pairs of Nifty Bank stocks: long one, short the other beyond 2σ,
                             out at the mean (Gatev et al. 12-month formation / 6-month trading)
  Indian stocks – monthly    momentum (vol-adjusted, 12-1, with market filter), low volatility, 52-week high,
                             1-month reversal: top 15 of the 200 most-traded stocks, rebalanced monthly
  Global assets (in INR)     buy-and-hold, 60/40, inverse-volatility all-weather, Faber trend (10-month
                             average), dual momentum, top-2 rotation, Nov–Apr only and turn-of-month Nifty,
                             Kaeppel's Nifty/gold ratio switch (21-month EMA), an Indian mutual-fund rotation
  Indian sectors (ETFs)      top 3 of ten NSE sector indices by 6-month return, monthly
  Crypto                     buy-and-hold BTC, BTC trend, BTC/ETH momentum

The selector, at every month end, uses ONLY the months before it: trailing 36-month Sharpe ratio of every
strategy with at least 24 months of history, keep the best 3 that beat cash over that window (at most one
crypto strategy), equal weights, empty slots in cash, 0.5% cost on every slot that changes. Its record from
the first month it can trade is the honest test of "pick the best strategy dynamically". The settings
(36 / 24 / 3 / 0.5%) are fixed in advance; other lookbacks are shown only as a sensitivity check.
"""
from __future__ import annotations

import math
import time
from statistics import NormalDist

import numpy as np
import pandas as pd

from global_assets import SECTORS

SEL = {"lookback": 36, "min_hist": 24, "top": 3, "switch_cost": 0.005, "max_crypto": 1}
SIGNAL_SLOTS = 5          # equal-weight positions for the rule-based stock strategies (₹7,000 each on ₹35,000)
RULE_IDS = ("turtle55", "donchian20", "golden_cross", "macd", "adx_trend", "keltner", "ibs", "rsi2", "bollinger_rev", "nr7_breakout")   # the keys of signal_rules()


# ============================================================== Indian stocks: rule-based signal engine
def run_signal_portfolio(P: dict, cfg: dict, entry: np.ndarray, exit_: np.ndarray, rank: np.ndarray,
                         liquid: np.ndarray, start_i: int, k: int = SIGNAL_SLOTS, max_hold: int | None = None,
                         state: dict | None = None) -> pd.Series:
    """Long-only, equal-weight slots. Signals on day-i close → trades at day i+1 open. Same costs as the
    swing backtest. Returns daily equity. If `state` is a dict, it is filled with the end state: open
    positions and the orders the last close triggers for the next open (column indices)."""
    O, C = P["O"].values, P["C"].values
    T, N = C.shape
    cs = cfg["cost_per_side"] + cfg["slippage_per_side"]
    cash = float(cfg["bt_capital"])
    pos: dict[int, list] = {}            # j → [qty, entry_i, last_px, missing]
    buy, sell = [], set()
    eq = []
    for i in range(start_i, T):
        o, c = O[i], C[i]
        for j in list(sell):
            if j in pos:
                q, _, last, _ = pos.pop(j)
                px = o[j] if o[j] > 0 else last
                cash += q * px * (1 - cs) - cfg["dp_charge"]
        equity_prev = cash + sum(p[0] * p[2] for p in pos.values())
        for j in buy:
            if len(pos) >= k or j in pos or not (o[j] > 0):
                continue
            qty = math.floor(min(equity_prev / k, cash) / (o[j] * (1 + cs)))
            if qty < 1:
                continue
            cash -= qty * o[j] * (1 + cs)
            pos[j] = [qty, i, o[j], 0]
        buy, sell = [], set()
        for j, p in pos.items():
            if c[j] > 0:
                p[2], p[3] = c[j], 0
            else:
                p[3] += 1
        eq.append(cash + sum(p[0] * p[2] for p in pos.values()))
        for j, p in pos.items():          # on the last day these are the orders for the next open

            if p[3] > 5 or exit_[i, j] or (max_hold and i - p[1] >= max_hold):
                sell.add(j)
        free = k - len(pos) + len(sell)
        if free > 0:
            cand = np.flatnonzero(entry[i] & liquid[i])
            cand = [j for j in cand if j not in pos]
            if cand:
                order = np.argsort(-np.nan_to_num(rank[i, cand], nan=-1e18))
                buy = [int(cand[x]) for x in order[:free]]
    if state is not None:
        state["holding"] = [{"j": int(j), "entry_i": int(p[1]), "entry": float(O[p[1], j]), "last": float(p[2])}
                            for j, p in sorted(pos.items(), key=lambda kv: kv[1][1])]
        state["buy"], state["sell"] = buy, sorted(int(j) for j in sell)
    return pd.Series(eq, index=P["C"].index[start_i:start_i + len(eq)], dtype=float)


def rule_holdings(P: dict, state: dict, slots: int = SIGNAL_SLOTS) -> dict:
    """What a rule strategy holds after the last close, and what that close tells it to do at the next open."""
    cols, idx = list(P["C"].columns), P["C"].index
    return {"kind": "rules", "as_of": idx[-1].date().isoformat(), "slots": slots,
            "hold": [{"symbol": cols[h["j"]], "since": idx[h["entry_i"]].date().isoformat(), "entry": round(h["entry"], 2),
                      "close": round(h["last"], 2), "ret_pct": round((h["last"] / h["entry"] - 1) * 100, 1)}
                     for h in state.get("holding", [])],
            "buy_next_open": [cols[j] for j in state.get("buy", [])],
            "sell_next_open": [cols[j] for j in state.get("sell", [])]}


def _rsi(C: pd.DataFrame, n: int) -> pd.DataFrame:
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def signal_rules(P: dict, f: dict, cfg: dict) -> dict:
    """Entry / exit / rank arrays for the textbook rule-based strategies."""
    C, H, L = P["C"], P["H"], P["L"]
    sma5, sma20 = C.rolling(5).mean(), C.rolling(20).mean()
    sma50, sma200 = f["sma50"], f["sma200"]
    mom = f["mom"].values
    up200 = (C > sma200)
    rsi2 = _rsi(C, 2)
    sd20 = C.rolling(20).std()
    rng = H - L
    nr7 = rng <= rng.rolling(7).min()
    macd = C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    # Wilder's directional movement (14): +DM/-DM and true range smoothed with his 1/14 average, DX → ADX
    w = lambda x: x.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    up_mv, dn_mv = H.diff(), -L.diff()
    pdm = up_mv.where((up_mv > dn_mv) & (up_mv > 0), 0.0)
    ndm = dn_mv.where((dn_mv > up_mv) & (dn_mv > 0), 0.0)
    pc = C.shift(1)
    tr = np.maximum(rng, np.maximum((H - pc).abs(), (L - pc).abs()))
    atr14 = w(tr)
    pdi, ndi = 100 * w(pdm) / atr14, 100 * w(ndm) / atr14
    adx = w(100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan))
    # Keltner's ten-day rule: 10-day average of the typical price ± the 10-day average daily range
    kc_mid, kc_rng = ((H + L + C) / 3).rolling(10).mean(), rng.rolling(10).mean()
    # Internal bar strength: where the close sits in the day's range (0 = at the low, 1 = at the high)
    ibs = (C - L) / rng.where(rng > 0)
    a = lambda x: x.fillna(False).values if isinstance(x, pd.DataFrame) else x
    return {
        "turtle55": {"label": "Turtle breakout (55-day high in, 20-day low out)", "source": "Richard Dennis' Turtle rules (System 2)",
                     "entry": a(C > H.shift(1).rolling(55).max()), "exit": a(C < L.shift(1).rolling(20).min()), "rank": mom},
        "donchian20": {"label": "Donchian breakout (20-day high in, 10-day low out)", "source": "Richard Donchian's 4-week rule; Turtle rules (System 1)",
                       "entry": a(C > H.shift(1).rolling(20).max()), "exit": a(C < L.shift(1).rolling(10).min()), "rank": mom},
        "golden_cross": {"label": "Golden cross (50-day above 200-day; out on the death cross)", "source": "Classic moving-average crossover",
                         "entry": a((sma50 > sma200) & (sma50.shift(1) <= sma200.shift(1))), "exit": a(sma50 < sma200), "rank": mom},
        "macd": {"label": "MACD trend (12,26,9: MACD crosses above its signal line; out when it falls below)", "source": "Gerald Appel, Technical Analysis: Power Tools for Active Investors",
                 "entry": a((macd > macd_sig) & (macd.shift(1) <= macd_sig.shift(1))), "exit": a(macd < macd_sig), "rank": mom},
        "adx_trend": {"label": "ADX trend (ADX(14) above 25 with +DI over -DI; out when -DI crosses above +DI)", "source": "J. Welles Wilder, New Concepts in Technical Trading Systems (1978)",
                      "entry": a((adx > 25) & (pdi > ndi)), "exit": a(ndi > pdi), "rank": mom},
        "keltner": {"label": "Keltner channel breakout (close above the 10-day typical price + 10-day range; out below the lower line)", "source": "Chester Keltner, How to Make Money in Commodities (1960), ten-day moving average rule",
                    "entry": a(C > kc_mid + kc_rng), "exit": a(C < kc_mid - kc_rng), "rank": mom},
        "ibs": {"label": "IBS mean reversion (close in the bottom 20% of the day's range, above the 200-day; out when it closes in the top 20%)", "source": "Alexander Pagonidis, The IBS Effect: Mean Reversion in Equity ETFs (NAAIM Wagner Award paper)",
                "entry": a(up200 & (ibs < 0.2)), "exit": a(ibs > 0.8), "rank": -ibs.values},
        "rsi2": {"label": "RSI-2 pullback (RSI(2) < 10 above the 200-day; out above the 5-day)", "source": "Larry Connors, Short Term Trading Strategies That Work",
                 "entry": a(up200 & (rsi2 < 10)), "exit": a(C > sma5), "rank": -rsi2.values, "max_hold": 10},
        "bollinger_rev": {"label": "Bollinger reversion (close below the lower band, above the 200-day; out at the 20-day)", "source": "John Bollinger's band rules",
                          "entry": a(up200 & (C < sma20 - 2 * sd20)), "exit": a(C > sma20), "rank": (-(C / (sma20 - 2 * sd20))).values, "max_hold": 20},
        "nr7_breakout": {"label": "NR7 breakout (narrowest range in 7 days, then a close above its high, above the 50-day)", "source": "Toby Crabel, Day Trading with Short Term Price Patterns",
                         "entry": a(nr7.shift(1) & (C > H.shift(1)) & (C > sma50)), "exit": a(C < sma20), "rank": mom, "max_hold": 20},
    }


# ============================================================== Indian stocks: pairs trading in Nifty banks
# Gatev, Goetzmann & Rouwenhorst (2006): 12-month formation, 6-month trading, open at 2σ, close when the spread
# crosses back (0σ), close everything at the end of the trading period. Pairs are chosen by the Engle–Granger
# cointegration test (Engle & Granger 1987; Vidyamurthy 2004) at 5%: MacKinnon's critical value for two series
# with a constant is about -3.34. All fixed in advance from those sources, never fitted.
NIFTY_BANK = ("HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK", "BANKBARODA", "PNB", "AUBANK",
              "FEDERALBNK", "IDFCFIRSTB", "CANBK", "YESBANK", "UNIONBANK")     # the 14 members since 31 Dec 2025
PAIRS = {"formation": 252, "trading": 126, "entry_z": 2.0, "exit_z": 0.0, "slots": SIGNAL_SLOTS, "crit": -3.34}


def engle_granger(a: np.ndarray, b: np.ndarray) -> dict:
    """Engle–Granger on log prices: a = alpha + beta·b + e by least squares, then an ADF test (one lag) on e."""
    X = np.column_stack([np.ones(len(b)), b])
    (alpha, beta), *_ = np.linalg.lstsq(X, a, rcond=None)
    e = a - alpha - beta * b
    de = np.diff(e)
    y, Z = de[1:], np.column_stack([e[1:-1], de[:-1]])
    g, *_ = np.linalg.lstsq(Z, y, rcond=None)
    res = y - Z @ g
    s2 = float(res @ res) / max(1, len(y) - 2)
    var = s2 * np.linalg.inv(Z.T @ Z)[0, 0]
    t = float(g[0] / math.sqrt(var)) if var > 0 else 0.0
    return {"alpha": float(alpha), "beta": float(beta), "t_stat": t, "sd": float(e.std(ddof=1))}


def form_pairs(L: pd.DataFrame, k: int = PAIRS["slots"]) -> list[dict]:
    """The k most strongly cointegrated pairs (5% level, positive hedge ratio) in a window of log closes."""
    ok = [s for s in L.columns if L[s].notna().all()]
    out = []
    for x in range(len(ok)):
        for y in range(x + 1, len(ok)):
            a, b = sorted((ok[x], ok[y]))
            eg = engle_granger(L[a].values, L[b].values)
            if eg["t_stat"] < PAIRS["crit"] and eg["beta"] > 0 and eg["sd"] > 0:
                out.append({"a": a, "b": b, **eg})
    return sorted(out, key=lambda p: p["t_stat"])[:k]


def run_pairs(P: dict, cfg: dict, symbols, start_i: int, state: dict | None = None) -> pd.Series:
    """Paper pairs portfolio: k slots of equity/k, each pair beta-weighted (₹ in A = slot/(1+β), in B = β·slot/(1+β)),
    one leg long and one short. Signals on the close, trades at the next open, the app's costs on every leg.
    Returns daily equity; `state` gets the current pairs, open trades, orders for the next open and all trades."""
    syms = [s for s in symbols if s in P["C"].columns]
    O, C = P["O"][syms].values, P["C"][syms].values
    idx, T = P["C"].index, len(P["C"].index)
    F, Tr, k, ez = PAIRS["formation"], PAIRS["trading"], PAIRS["slots"], PAIRS["entry_z"]
    col = {s: n for n, s in enumerate(syms)}
    cs = cfg["cost_per_side"] + cfg["slippage_per_side"]
    cash, last = float(cfg["bt_capital"]), np.full(len(syms), np.nan)
    pairs, formed, opn, trades, eq = [], None, {}, [], []
    to_open, to_close = [], []
    next_form = max(start_i, F - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        LC = np.log(np.where(C > 0, C, np.nan))

    def z_of(p, i):
        la, lb = LC[i, col[p["a"]]], LC[i, col[p["b"]]]
        return (la - p["alpha"] - p["beta"] * lb) / p["sd"]

    for i in range(start_i, T):
        o = O[i]
        px = lambda j: o[j] if o[j] > 0 else last[j]
        for key in to_close:
            t = opn.pop(key)
            ja, jb = col[t["a"]], col[t["b"]]
            pa, pb = px(ja), px(jb)
            cash += t["qa"] * pa + t["qb"] * pb - cs * (abs(t["qa"]) * pa + abs(t["qb"]) * pb) - cfg["dp_charge"]
            pnl = t["qa"] * (pa - t["pa"]) + t["qb"] * (pb - t["pb"]) - cs * (abs(t["qa"]) * (pa + t["pa"]) + abs(t["qb"]) * (pb + t["pb"]))
            trades.append({"long": t["long"], "short": t["short"], "entry_i": t["entry_i"], "exit_i": i,
                           "pnl": float(pnl), "ret_pct": round(float(pnl / t["slot"] * 100), 2)})
        equity_prev = cash + sum(t["qa"] * last[col[t["a"]]] + t["qb"] * last[col[t["b"]]] for t in opn.values())
        for p, side, z in to_open:          # side +1: long A / short B (spread too low); -1: short A / long B
            ja, jb = col[p["a"]], col[p["b"]]
            if len(opn) >= k or not (o[ja] > 0 and o[jb] > 0):
                continue
            slot = equity_prev / k
            qa = side * slot / (1 + p["beta"]) / o[ja]
            qb = -side * slot * p["beta"] / (1 + p["beta"]) / o[jb]
            cash -= qa * o[ja] + qb * o[jb] + cs * (abs(qa) * o[ja] + abs(qb) * o[jb])
            opn[(p["a"], p["b"])] = {"a": p["a"], "b": p["b"], "qa": qa, "qb": qb, "pa": o[ja], "pb": o[jb], "side": side,
                                     "slot": slot, "entry_i": i, "z_entry": z, "missing": 0, "p": p,
                                     "long": p["a"] if side > 0 else p["b"], "short": p["b"] if side > 0 else p["a"]}
        to_open, to_close = [], []
        c = C[i]
        good = c > 0
        last = np.where(good, c, last)
        for t in opn.values():
            t["missing"] = 0 if good[col[t["a"]]] and good[col[t["b"]]] else t["missing"] + 1
        eq.append(cash + sum(t["qa"] * last[col[t["a"]]] + t["qb"] * last[col[t["b"]]] for t in opn.values()))
        if i >= next_form:                  # end of a trading period (or the first formation): close all, re-form
            to_close = list(opn)
            pairs = form_pairs(pd.DataFrame(LC[i - F + 1: i + 1], columns=syms))
            formed, next_form = i, i + Tr
            continue
        for key, t in opn.items():
            z = z_of(t["p"], i)
            if t["missing"] > 5 or (t["side"] < 0 and z <= PAIRS["exit_z"]) or (t["side"] > 0 and z >= PAIRS["exit_z"]):
                to_close.append(key)
        free = k - len(opn) + len(to_close)
        cand = []
        for p in pairs:
            if (p["a"], p["b"]) in opn:
                continue
            z = z_of(p, i)
            if np.isfinite(z) and abs(z) > ez:
                cand.append((p, -1 if z > 0 else 1, float(z)))
        to_open = sorted(cand, key=lambda x: -abs(x[2]))[:max(0, free)]
    if state is not None:
        state.update(pairs=pairs, formed_i=formed, trades=trades, buy=to_open, sell=list(to_close),
                     holding=[{**{x: t[x] for x in ("long", "short", "entry_i", "z_entry", "side")},
                               "ret_pct": round(float((t["qa"] * (last[col[t["a"]]] - t["pa"]) + t["qb"] * (last[col[t["b"]]] - t["pb"]))
                                                      / t["slot"] * 100), 1),
                               "z": round(float(z_of(t["p"], T - 1)), 2)} for t in opn.values()],
                     z_now={(p["a"], p["b"]): z_of(p, T - 1) for p in pairs})
    return pd.Series(eq, index=idx[start_i:start_i + len(eq)], dtype=float)


def pairs_holdings(P: dict, state: dict) -> dict:
    idx = P["C"].index
    d = lambda i: idx[i].date().isoformat()
    zn = state.get("z_now", {})
    r2 = lambda x: round(float(x), 2) if x is not None and np.isfinite(x) else None
    return {"kind": "pairs", "as_of": d(-1), "slots": PAIRS["slots"],
            "formed_on": d(state["formed_i"]) if state.get("formed_i") is not None else None,
            "days_to_reformation": (state["formed_i"] + PAIRS["trading"] - (len(idx) - 1)) if state.get("formed_i") is not None else None,
            "pairs": [{"a": p["a"], "b": p["b"], "beta": round(p["beta"], 3), "t_stat": round(p["t_stat"], 2),
                       "z": r2(zn.get((p["a"], p["b"])))} for p in state.get("pairs", [])],
            "hold": [{"long": h["long"], "short": h["short"], "since": d(h["entry_i"]), "z_entry": r2(h["z_entry"]),
                      "z": h["z"], "ret_pct": h["ret_pct"]} for h in state.get("holding", [])],
            "open_next": [{"long": p["a"] if s > 0 else p["b"], "short": p["b"] if s > 0 else p["a"], "z": r2(z)}
                          for p, s, z in state.get("buy", [])],
            "close_next": [{"a": a, "b": b} for a, b in state.get("sell", [])]}


# ============================================================== Indian stocks: monthly rankings
def _base(f, P, i, cfg, universe=200, need=252):
    s = pd.DataFrame({"close": P["C"].iloc[i], "turn": f["avgturn20"].iloc[i], "days": f["days"].iloc[i]})
    s = s[(s["close"] >= cfg["min_price"]) & (s["days"] >= need) & s["turn"].notna()]
    return s.nlargest(universe, "turn")


def rank_mom12_1(f, P, i, cfg, universe=200):
    s = _base(f, P, i, cfg, universe)
    C = P["C"]
    s["score"] = (C.iloc[i - 21] / C.iloc[i - 252] - 1).reindex(s.index) if i >= 252 else np.nan
    return s.dropna(subset=["score"]).sort_values("score", ascending=False)


def rank_lowvol(f, P, i, cfg, universe=200):
    s = _base(f, P, i, cfg, universe)
    r = P["C"].iloc[max(0, i - 252): i + 1].pct_change(fill_method=None)
    s["score"] = -r.std().reindex(s.index)
    return s.dropna(subset=["score"]).sort_values("score", ascending=False)


def rank_high52(f, P, i, cfg, universe=200):
    s = _base(f, P, i, cfg, universe)
    s["score"] = (P["C"].iloc[i] / P["H"].iloc[max(0, i - 251): i + 1].max()).reindex(s.index)
    return s.dropna(subset=["score"]).sort_values("score", ascending=False)


def rank_reversal(f, P, i, cfg, universe=200):
    s = _base(f, P, i, cfg, universe)
    s["score"] = -(P["C"].iloc[i] / P["C"].iloc[i - 21] - 1).reindex(s.index)
    return s.dropna(subset=["score"]).sort_values("score", ascending=False)


def monthly_holdings(P: dict, f: dict, cfg: dict, rank_fn, market_filter: bool = False, n_hold: int = 15,
                     universe: int = 200, capital: float | None = None) -> dict:
    """A monthly strategy's list, chosen exactly as run_momentum_portfolio chooses it: `hold` is the list from
    the last finished month end (what the strategy holds now), `today` is the same ranking on the latest
    close (a preview of the next month end, not a trade). Slot size = capital / n_hold (a fresh paper account
    of `capital`, default bt_capital), so a stock whose one share costs more than 95% of a slot is left out."""
    dates = P["C"].index
    T = len(dates)
    slot = float(capital if capital is not None else cfg["bt_capital"]) / n_hold

    def pick(i):
        n_c, n_200 = f["nifty"].iloc[i], f["nifty200"].iloc[i]
        if market_filter and n_200 > 0 and n_c < n_200:
            return True, []
        r = rank_fn(f, P, i, cfg, universe)
        r = r[r["close"] <= slot * 0.95]
        return False, [{"symbol": s, "close": round(float(c), 2)} for s, c in r["close"].iloc[:n_hold].items()]

    ends = [i for i in range(cfg["bt_warmup"], T - 1) if dates[i + 1].month != dates[i].month]
    cash, hold = pick(ends[-1]) if ends else (False, [])
    cash_t, today = pick(T - 1)
    return {"kind": "monthly", "as_of": dates[-1].date().isoformat(),
            "picked_on": dates[ends[-1]].date().isoformat() if ends else None,
            "slot": round(slot), "cash": cash, "hold": hold, "cash_today": cash_t, "today": today}


# ============================================================== global assets (monthly allocation)
# What to actually hold for each asset. Indian assets come from the top fund of the matching mf.json bucket
# (the mutual-fund review's own ranking); the rest are named by hand, because mf.json does not rank them.
ASSET_BUCKET = {"NIFTY": "idx_n50", "GOLD": "gold", "CASH": "liquid"}
OVERSEAS_NOTE = ("Overseas fund-of-funds have paused new money at times under SEBI's industry-wide overseas "
                 "investment limit – check the fund house's latest notice before a lump sum or SIP.")
SECTOR_NOTE = "Sector ETFs can trade thinly – use a limit order close to the fund's live NAV (iNAV)."
NAMED_FUNDS = {
    "NIFTY": ("Nifty 50 index fund (direct plan, growth)", ""),
    "GOLD": ("Gold ETF or gold fund-of-fund (direct plan, growth)", ""),
    "CASH": ("Liquid fund (direct plan, growth)", ""),
    "SP500": ("Motilal Oswal S&P 500 Index Fund (direct plan)", OVERSEAS_NOTE),
    "NASDAQ100": ("Motilal Oswal Nasdaq 100 Fund of Fund or ICICI Prudential Nasdaq 100 Index Fund (direct plan)",
                  OVERSEAS_NOTE),
    "USBOND": ("US 7–10 year Treasury ETF (e.g. IEF) through the overseas remittance route",
               "No Indian fund tracks US Treasuries closely; remittances above ₹10 lakh a year attract TCS."),
    "BTC": ("Bitcoin on an Indian exchange", "30% tax on gains, losses can't be set off, 1% TDS on sales."),
    "ETH": ("Ether on an Indian exchange", "30% tax on gains, losses can't be set off, 1% TDS on sales."),
    "SEC_AUTO": ("Nippon India Nifty Auto ETF", SECTOR_NOTE),
    "SEC_BANK": ("Nippon India ETF Nifty Bank BeES", SECTOR_NOTE),
    "SEC_ENERGY": ("Axis Nifty Energy ETF", SECTOR_NOTE),
    "SEC_FMCG": ("ICICI Prudential Nifty FMCG ETF", SECTOR_NOTE),
    "SEC_INFRA": ("ICICI Prudential Nifty Infrastructure ETF", SECTOR_NOTE),
    "SEC_IT": ("ICICI Prudential Nifty IT ETF", SECTOR_NOTE),
    "SEC_METAL": ("ICICI Prudential Nifty Metal ETF", SECTOR_NOTE),
    "SEC_PHARMA": ("Nippon India Nifty Pharma ETF", SECTOR_NOTE),
    "SEC_PSUBANK": ("Kotak Nifty PSU Bank ETF", SECTOR_NOTE),
    "SEC_REALTY": ("Motilal Oswal Nifty Realty ETF", SECTOR_NOTE),
}


def asset_funds(mf: dict | None) -> dict:
    """asset → {fund, code, from, note, nav_date}: the real fund to hold for each asset a strategy can pick.
    from = "mf" (top fund of its mf.json bucket), "named" (a fund named by hand) or "generic" (no ranking)."""
    buckets = (mf or {}).get("buckets") or {}
    out = {}
    for a, (name, note) in NAMED_FUNDS.items():
        top = ((buckets.get(ASSET_BUCKET.get(a)) or {}).get("top") or [None])[0]
        if top and top.get("name"):
            out[a] = {"fund": top["name"], "code": top.get("code"), "from": "mf", "note": note,
                      "nav_date": (mf or {}).get("nav_date"), "cagr_3y": top.get("cagr_3y")}
        else:
            out[a] = {"fund": name, "code": None, "from": "generic" if a in ASSET_BUCKET else "named", "note": note}
    return out


def _monthly(A: pd.DataFrame) -> pd.DataFrame:
    return A.resample("ME").last()


def run_allocation(A: pd.DataFrame, weight_fn, cost: float = 0.002, start=None) -> pd.Series:
    """Month-end rebalanced allocation. weight_fn(M, t) sees month-end prices up to month t only and
    returns {asset: weight}; the weights earn month t+1's returns. Cost on turnover. Month-end equity."""
    M = _monthly(A)
    R = M.pct_change()
    eq, val, w_prev = [], 100.0, {}
    idx = M.index
    started = False
    for t in range(len(idx) - 1):
        w = weight_fn(M.iloc[: t + 1], t)
        if w is None and not started:       # its assets don't have enough history yet: no curve before it can trade
            continue
        started = True
        w = w or {"CASH": 1.0}
        turnover = sum(abs(w.get(a, 0) - w_prev.get(a, 0)) for a in set(w) | set(w_prev))
        r = sum(wt * (R.iloc[t + 1].get(a, 0) if pd.notna(R.iloc[t + 1].get(a, np.nan)) else 0) for a, wt in w.items())
        val *= (1 + r) * (1 - cost * turnover)
        eq.append((idx[t + 1], val))
        w_prev = w
    s = pd.Series(dict(eq), dtype=float)
    return s[s.index >= pd.Timestamp(start)] if start is not None else s


def _ok(M, a, months):
    return a in M and M[a].iloc[-months - 1:].notna().all() if len(M) > months else False


def _ret(M, a, months):
    return M[a].iloc[-1] / M[a].iloc[-1 - months] - 1


# ---- valuation timing: Franklin India Dynamic PE Ratio FoF's table (Nifty 50 month-end P/E band → equity range).
# Equity is the middle of each published range (≤12: 90–100%, 12–16: 70–90%, 16–20: 50–70%, 20–24: 30–50%,
# 24–28: 10–30%, above 28: 0–10%); the rest sits in the liquid fund. Fixed from the scheme document, never fitted.
PE_BANDS = ((12, .95), (16, .80), (20, .60), (24, .40), (28, .20), (float("inf"), .05))


# ---- turn of the month: trades inside the month, so it runs on daily closes instead of month-end weights
TOM = ("Nifty only on the last 4 and first 3 trading days of each month, else liquid fund",
       "Turn-of-the-month effect: Etula, Rinne, Suominen & Vaittinen, Dash for Cash (Review of Financial Studies, 2020)",
       "Global assets (INR)")


def turn_of_month_days(nifty: pd.Series) -> pd.Series:
    """Trading day → is its return earned (last 4 or first 3 trading days of the month)? A weekday whose close
    didn't move is a carried-forward holiday, not a trading day. Finished months use their real trading days
    (the exchange publishes its holidays ahead, so this isn't foresight); the month the data stops in counts
    the weekdays left, so around an unlisted holiday the latest signal can be a day late."""
    s = nifty.dropna()
    d = s.index[s.diff().ne(0)]
    month = pd.Series(d.to_period("M"), index=d)
    g = month.groupby(month)
    first = (g.cumcount() < 3) & (month != month.iloc[0])          # the first month may start part-way through
    last = g.cumcount(ascending=False) < 4
    now = month == month.iloc[-1]
    left = pd.Series([len(pd.bdate_range(x, x + pd.offsets.MonthEnd(0))) for x in d[now.values]], index=d[now.values])
    last[now] = left <= 4
    return first | last


def turn_of_month_next(nifty: pd.Series) -> dict:
    """What to hold from the last close in `nifty` into the next session."""
    s = nifty.dropna()
    ahead = pd.concat([s, pd.Series([np.inf], index=[s.index[-1] + pd.offsets.BDay()])])     # only its date matters
    return {"NIFTY": 1.0} if turn_of_month_days(ahead).iloc[-1] else {"CASH": 1.0}


def run_turn_of_month(A: pd.DataFrame, cost: float = 0.002) -> tuple[pd.Series, dict]:
    """(month-end equity, what to hold for the next session). Switches at the close before the window opens and
    at the close that ends it; cost on turnover, as in run_allocation (a full swap is a turnover of 2)."""
    nifty = A["NIFTY"].dropna()
    hold = turn_of_month_days(nifty)
    px = A.loc[hold.index, ["NIFTY", "CASH"]].pct_change().fillna(0.0)
    r = px["NIFTY"].where(hold, px["CASH"])
    turnover = 2.0 * (hold != hold.shift()).astype(float)
    turnover.iloc[0] = 1.0
    return month_end(100 * ((1 + r) * (1 - cost * turnover)).cumprod()), turn_of_month_next(nifty)


def allocation_rules() -> dict:
    eqs = ["NIFTY", "SP500", "GOLD", "USBOND"]

    def bh(a):
        return lambda M, t: {a: 1.0} if _ok(M, a, 1) else None

    def sixty_forty(M, t):
        return {"NIFTY": 0.6, "CASH": 0.4} if _ok(M, "NIFTY", 1) else None

    def all_weather(M, t):
        avail = [a for a in eqs if _ok(M, a, 12)]
        if len(avail) < 2:
            return None
        vol = {a: M[a].iloc[-13:].pct_change().std() for a in avail}
        inv = {a: 1 / v for a, v in vol.items() if v > 0}
        tot = sum(inv.values())
        return {a: v / tot for a, v in inv.items()}

    def faber(M, t):
        avail = [a for a in eqs if _ok(M, a, 10)]
        if not avail:
            return None
        w = {}
        for a in avail:
            tgt = a if M[a].iloc[-1] > M[a].iloc[-10:].mean() else "CASH"
            w[tgt] = w.get(tgt, 0) + 1 / len(avail)
        return w

    def dual(M, t):
        if not (_ok(M, "NIFTY", 12) and _ok(M, "SP500", 12)):
            return None
        win = max(("NIFTY", "SP500"), key=lambda a: _ret(M, a, 12))
        if _ret(M, win, 12) > _ret(M, "CASH", 12):
            return {win: 1.0}
        return {"USBOND": 1.0} if _ok(M, "USBOND", 1) else {"CASH": 1.0}

    def top2(M, t):
        pool = [a for a in ["NIFTY", "SP500", "NASDAQ100", "GOLD", "USBOND"] if _ok(M, a, 12)]
        if len(pool) < 3:
            return None
        sc = {a: np.mean([_ret(M, a, m) for m in (3, 6, 12)]) for a in pool}
        cash = np.mean([_ret(M, "CASH", m) for m in (3, 6, 12)])
        best = [a for a in sorted(sc, key=sc.get, reverse=True)[:2] if sc[a] > cash]
        w = {a: 0.5 for a in best}
        if len(best) < 2:
            w["CASH"] = 1 - 0.5 * len(best)
        return w

    def mf_rotation(M, t):
        pool = [a for a in ["NIFTY", "SP500", "GOLD"] if _ok(M, a, 6)]
        if not pool:
            return None
        best = max(pool, key=lambda a: _ret(M, a, 6))
        return {best: 1.0} if _ret(M, best, 6) > _ret(M, "CASH", 6) else {"CASH": 1.0}

    def sell_in_may(M, t):
        if not _ok(M, "NIFTY", 1):
            return None
        return {"NIFTY": 1.0} if (M.index[-1].month % 12) + 1 in (11, 12, 1, 2, 3, 4) else {"CASH": 1.0}

    def sector_rotation(M, t):
        pool = [a for a in SECTORS if _ok(M, a, 6)]
        if len(pool) < 6:                       # a top three needs at least twice as many sectors to choose from
            return None
        return {a: 1 / 3 for a in sorted(pool, key=lambda a: _ret(M, a, 6), reverse=True)[:3]}

    def pe_bands(M, t):
        if "NIFTY_PE" not in M or "NIFTY" not in M or pd.isna(M["NIFTY"].iloc[-1]):
            return None
        pe = M["NIFTY_PE"].iloc[-3:].dropna()          # a missing month-end file: the last P/E, up to 2 months old
        if pe.empty:
            return None
        eq = next(w for hi, w in PE_BANDS if pe.iloc[-1] <= hi)
        return {"NIFTY": eq, "CASH": round(1 - eq, 2)}

    def gold_nifty_switch(M, t):
        # Kaeppel's SPX/gold rule on Nifty: ratio above its 21-month EMA → equity, below → gold, acted on a month
        # late ("wait one month"). Settings exactly as published; the ratio is of rupee prices.
        P = M.iloc[:-1]                                    # the wait: last month's reading decides
        if not (_ok(P, "NIFTY", 20) and _ok(P, "GOLD", 20)):
            return None
        ratio = (P["NIFTY"] / P["GOLD"]).dropna()
        ema = ratio.ewm(span=21, adjust=False).mean()
        return {"NIFTY": 1.0} if ratio.iloc[-1] > ema.iloc[-1] else {"GOLD": 1.0}

    def btc_trend(M, t):
        if not _ok(M, "BTC", 10):
            return None
        return {"BTC": 1.0} if M["BTC"].iloc[-1] > M["BTC"].iloc[-10:].mean() else {"CASH": 1.0}

    def crypto_mom(M, t):
        pool = [a for a in ("BTC", "ETH") if _ok(M, a, 3)]
        if not pool:
            return None
        best = max(pool, key=lambda a: _ret(M, a, 3))
        return {best: 1.0} if _ret(M, best, 3) > 0 else {"CASH": 1.0}

    G = "Global assets (INR)"
    return {
        "bh_nifty": ("Buy & hold Nifty 50", "Benchmark", G, bh("NIFTY")),
        "bh_sp500": ("Buy & hold S&P 500 (in rupees)", "Benchmark", G, bh("SP500")),
        "bh_nasdaq": ("Buy & hold Nasdaq 100 (in rupees)", "Benchmark", G, bh("NASDAQ100")),
        "bh_gold": ("Buy & hold gold (in rupees)", "Benchmark", G, bh("GOLD")),
        "sixty_forty": ("60% Nifty / 40% debt, rebalanced monthly", "Classic balanced portfolio", G, sixty_forty),
        "all_weather": ("All-weather: Nifty, S&P 500, gold, US bonds weighted by inverse volatility", "Risk parity (Bridgewater-style, simplified)", G, all_weather),
        "faber_trend": ("Trend: each of Nifty, S&P 500, gold, US bonds only while above its 10-month average", "Mebane Faber, A Quantitative Approach to Tactical Asset Allocation", G, faber),
        "dual_momentum": ("Dual momentum: stronger of Nifty / S&P 500 if it beats cash over 12 months, else US bonds", "Gary Antonacci, Dual Momentum Investing", G, dual),
        "top2_rotation": ("Top-2 rotation of Nifty, S&P 500, Nasdaq, gold, US bonds by 3/6/12-month return", "Relative-strength asset rotation", G, top2),
        "sell_in_may": ("Sell in May: Nifty from November to April, liquid fund from May to October", "Bouman & Jacobsen, The Halloween Indicator (American Economic Review, 2002)", G, sell_in_may),
        "pe_bands": ("Valuation: Nifty / liquid fund by the Nifty 50 P/E band each month end (P/E ≤ 12 → 95% Nifty … above 28 → 5%)",
                     "Franklin India Dynamic PE Ratio Fund of Funds allocation table (scheme document until Oct 2019); Nifty P/E as NSE published it",
                     G, pe_bands),
        "gold_nifty_switch": ("Nifty / gold switch: Nifty while the Nifty-to-gold ratio is above its 21-month EMA, else gold (a month's wait)",
                              "Jay Kaeppel, The SPX/Gold Ratio (Investing.com, Oct 2018): 21-month EMA, one-month wait; applied to Nifty in rupees",
                              G, gold_nifty_switch),
        "mf_rotation": ("Mutual-fund rotation: Nifty / S&P 500 FoF / gold FoF by 6-month return, else liquid fund", "Relative-strength rotation with funds you can buy in India", "Mutual funds", mf_rotation),
        "sector_rotation": ("Sector rotation: the 3 strongest of 10 Nifty sectors by 6-month return, monthly", "Mebane Faber, Relative Strength Strategies for Investing (top 3 of 10 sectors, no trend filter)", "Indian sectors (ETFs)", sector_rotation),
        "bh_btc": ("Buy & hold Bitcoin (in rupees)", "Benchmark", "Crypto", bh("BTC")),
        "btc_trend": ("Bitcoin only while above its 10-month average, else cash", "Trend following", "Crypto", btc_trend),
        "crypto_mom": ("Stronger of BTC / ETH by 3-month return if positive, else cash", "Momentum", "Crypto", crypto_mom),
    }


# ============================================================== stats + selector
def month_end(e: pd.Series) -> pd.Series:
    return e.resample("ME").last().dropna()


def stats(m: pd.Series, cash_m: float = (1.06 ** (1 / 12) - 1)) -> dict:
    """Stats from a month-end equity curve."""
    m = m.dropna()
    if len(m) < 3:
        return {}
    r = m.pct_change().dropna()
    yrs = len(r) / 12
    cagr = (m.iloc[-1] / m.iloc[0]) ** (1 / yrs) - 1 if m.iloc[-1] > 0 else -1
    sd = r.std()
    dd = (m / m.cummax() - 1).min()
    return {"cagr_pct": round(cagr * 100, 1), "vol_pct": round(sd * math.sqrt(12) * 100, 1),
            "sharpe": round((r.mean() - cash_m) / sd * math.sqrt(12), 2) if sd > 0 else None,
            "max_drawdown_pct": round(dd * 100, 1), "months": int(len(r)),
            "start": m.index[0].date().isoformat(), "end": m.index[-1].date().isoformat()}


def walk_forward(M: pd.DataFrame, crypto: set, lookback: int = SEL["lookback"], min_hist: int = SEL["min_hist"],
                 top: int = SEL["top"], switch_cost: float = SEL["switch_cost"], max_crypto: int = SEL["max_crypto"],
                 cash_m: float = (1.06 ** (1 / 12) - 1)):
    """M: month-end equity per strategy (NaN before it exists). At each month end t, choose with data up to
    t only; earn month t+1. Returns (equity series, list of {month, chosen})."""
    R = M.pct_change(fill_method=None)
    val, eq, log, prev = 100.0, [], [], []
    for t in range(len(M.index)):
        hist = R.iloc[max(0, t - lookback + 1): t + 1]
        ok = [c for c in M.columns if hist[c].notna().sum() >= min(min_hist, lookback)]
        sc = {}
        for c in ok:
            x = hist[c].dropna()
            if x.std() > 0 and x.mean() > cash_m:
                sc[c] = (x.mean() - cash_m) / x.std()
        chosen, ncr = [], 0
        for c in sorted(sc, key=sc.get, reverse=True):
            if c in crypto:
                if ncr >= max_crypto:
                    continue
                ncr += 1
            chosen.append(c)
            if len(chosen) >= top:
                break
        if t + 1 >= len(M.index):        # latest month end: today's choice, nothing earned yet
            log.append({"month": M.index[t].date().isoformat(), "chosen": chosen, "latest": True,
                        "scores": {c: round(float(sc[c] * math.sqrt(12)), 2) for c in chosen}})
            break
        nxt = R.iloc[t + 1]
        rets = [nxt[c] if pd.notna(nxt[c]) else 0.0 for c in chosen] + [cash_m] * (top - len(chosen))
        changed = len(set(chosen) ^ set(prev)) / 2 if prev or chosen else 0
        val *= (1 + float(np.mean(rets))) * (1 - switch_cost * changed / top)
        eq.append((M.index[t + 1], val))
        log.append({"month": M.index[t].date().isoformat(), "chosen": chosen,
                    "scores": {c: round(float(sc[c] * math.sqrt(12)), 2) for c in chosen}})
        prev = chosen
    return pd.Series(dict(eq), dtype=float), log


STCG = 0.208      # Indian short-term capital-gains tax on listed equity: 20% (from 23 Jul 2024) + 4% cess


def after_tax(e: pd.Series, rate: float = STCG) -> pd.Series:
    """Month-end equity after paying `rate` on each calendar year's gain at the December month end, with
    losses carried forward. A rough check for a strategy that switches monthly (so almost every gain is
    short-term); the year-to-date gain at the end of the series is left untaxed."""
    e = e.dropna()
    if len(e) < 2:
        return e.copy()
    out, a, a0, loss = [e.iloc[0]], float(e.iloc[0]), float(e.iloc[0]), 0.0
    for t in range(1, len(e)):
        a *= e.iloc[t] / e.iloc[t - 1]
        if e.index[t].month == 12:
            g = a - a0
            if g > 0:
                taxable = max(0.0, g - loss)
                loss = max(0.0, loss - g)
                a -= rate * taxable
            else:
                loss += -g
            a0 = a
        out.append(a)
    return pd.Series(out, index=e.index, dtype=float)


def deflated_sharpe(r: pd.Series, n_trials: int, sr_var: float) -> float | None:
    """Bailey & López de Prado: probability that the best of n_trials strategies has a true Sharpe > 0,
    given the spread of Sharpe ratios across trials (all per-period, monthly)."""
    r = r.dropna()
    T = len(r)
    if T < 12 or n_trials < 2 or r.std() == 0:
        return None
    sr = r.mean() / r.std()
    g = 0.5772156649
    nd = NormalDist()
    sr0 = math.sqrt(max(sr_var, 1e-12)) * ((1 - g) * nd.inv_cdf(1 - 1 / n_trials) + g * nd.inv_cdf(1 - 1 / (n_trials * math.e)))
    skew, kurt = float(r.skew()), float(r.kurt()) + 3
    den = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return round(nd.cdf((sr - sr0) * math.sqrt(T - 1) / den), 3)


# ============================================================== run everything
def build(P: dict, f: dict, cfg: dict, nifty: pd.Series, assets: pd.DataFrame | None, split) -> dict:
    from backtest import run_backtest, run_momentum_portfolio
    from strategy import momentum_ranking
    t0 = time.time()
    curves, meta, holdings = {}, {}, {}
    warm = cfg["bt_warmup"]

    def add(sid, label, source, market, e):
        if e is None or len(e) < 3:
            return
        curves[sid] = month_end(e)
        meta[sid] = {"label": label, "source": source, "market": market}

    # --- the app's own swing funnels
    try:
        from orderblock import compute
        ob = compute(P, f, cfg)
        fob = {**f, **{k: v for k, v in ob.items() if k != "zones"}}
    except Exception as e:  # pragma: no cover
        print("library: order blocks unavailable:", e)
        fob = None
    for sid, label, strat, extra, ff in [
            ("swing_baseline", "Live funnel: trend + volume breakout/pullback (baseline)", "baseline", {}, f),
            ("swing_adaptive", "Regime-adaptive momentum funnel", "adaptive", {}, f),
            ("swing_breakout", "Adaptive funnel, breakouts only", "adaptive", {"breakout_only": True}, f),
            ("swing_orderblock", "Order-block first retest (daily)", "orderblock", {}, fob)]:
        if ff is None:
            continue
        add(sid, label, "This app", "Indian stocks – swing", run_backtest(P, ff, dict(cfg, **extra), strat).equity)
    print(f"library: swing funnels ({time.time() - t0:.0f}s)")

    # --- textbook rule strategies
    liquid = ((f["avgturn20"] >= cfg["min_turnover_cr"]) & (P["C"] >= cfg["min_price"]) & (f["days"] >= 200)).values
    for sid, r in signal_rules(P, f, cfg).items():
        st = {}
        e = run_signal_portfolio(P, cfg, r["entry"], r["exit"], r["rank"], liquid, warm, max_hold=r.get("max_hold"), state=st)
        add(sid, r["label"], r["source"], "Indian stocks – rules", e)
        if sid in curves:
            holdings[sid] = rule_holdings(P, st)
    print(f"library: rule strategies ({time.time() - t0:.0f}s)")

    # --- pairs trading in the Nifty Bank stocks (long one bank, short another)
    banks = [b for b in NIFTY_BANK if b in P["C"].columns]
    if len(banks) >= 2:
        st = {}
        add("pairs_banks", "Pairs trading in Nifty Bank stocks (cointegrated pairs, in beyond 2σ, out at the mean)",
            "Gatev, Goetzmann & Rouwenhorst, Pairs Trading (Review of Financial Studies, 2006): 12-month formation, "
            "6-month trading; Engle–Granger cointegration test at 5% (Vidyamurthy, Pairs Trading, 2004)",
            "Indian stocks – pairs", run_pairs(P, cfg, banks, warm, state=st))
        if "pairs_banks" in curves:
            holdings["pairs_banks"] = pairs_holdings(P, st)
    print(f"library: pairs ({time.time() - t0:.0f}s)")

    # --- monthly portfolios
    for sid, label, source, kw in [
            ("m_mom_voladj", "Top-15 volatility-adjusted momentum, monthly", "NSE Nifty200 Momentum 30 method", {"rank_fn": momentum_ranking}),
            ("m_mom_filter", "Top-15 momentum, cash when Nifty < 200-day average", "Momentum + Faber market filter", {"rank_fn": momentum_ranking, "market_filter": True, "cash_yield": 0.06}),
            ("m_mom12_1", "Top-15 by 12-month return skipping the last month", "Jegadeesh & Titman (1993)", {"rank_fn": rank_mom12_1}),
            ("m_lowvol", "15 least-volatile of the 200 most-traded stocks", "Low-volatility anomaly (Haugen; Nifty Low Vol 30)", {"rank_fn": rank_lowvol}),
            ("m_high52", "Top-15 closest to their 52-week high", "George & Hwang (2004)", {"rank_fn": rank_high52}),
            ("m_reversal", "15 biggest 1-month losers (short-term reversal)", "Jegadeesh (1990), Lehmann (1990)", {"rank_fn": rank_reversal})]:
        add(sid, label, source, "Indian stocks – monthly", run_momentum_portfolio(P, f, cfg, n_hold=15, universe=200, **kw).equity)
        if sid in curves:
            holdings[sid] = monthly_holdings(P, f, cfg, kw["rank_fn"], market_filter=kw.get("market_filter", False))
    print(f"library: monthly portfolios ({time.time() - t0:.0f}s)")

    # --- global assets, mutual funds, crypto
    crypto = set()
    current = {}
    if assets is not None and len(assets):
        for sid, (label, source, market, fn) in allocation_rules().items():
            e = run_allocation(assets, fn)
            if e.notna().sum() >= 3:
                curves[sid] = e
                meta[sid] = {"label": label, "source": source, "market": market}
                if market == "Crypto":
                    crypto.add(sid)
                Mm = _monthly(assets)
                w = fn(Mm, len(Mm) - 1) or {"CASH": 1.0}
                current[sid] = {a: round(float(x), 3) for a, x in w.items()}
        e, w = run_turn_of_month(assets)
        add("turn_of_month", *TOM, e)
        if "turn_of_month" in curves:
            current["turn_of_month"] = w
    print(f"library: asset strategies ({time.time() - t0:.0f}s)")

    # align: common month grid, each curve rebased to 100 at its first value
    M = pd.DataFrame(curves).sort_index()
    M = M.apply(lambda s: s / s.dropna().iloc[0] * 100 if s.notna().any() else s)
    nm = month_end(nifty)
    nifty_m = nm.reindex(M.index, method="ffill")
    sp = pd.Timestamp(split)

    rows = []
    for sid in M.columns:
        s = M[sid].dropna()
        rows.append({"id": sid, **meta[sid], "all": stats(s), "in_sample": stats(s[s.index < sp]),
                     "out_of_sample": stats(s[s.index >= sp - pd.offsets.MonthEnd(1)])})
    sel, log = walk_forward(M, crypto)
    first = next((i for i, x in enumerate(log) if x["chosen"]), None)
    sel = sel.iloc[first:] if first is not None else sel
    if len(sel):
        sel = sel / sel.iloc[0] * 100                   # chart and stats start at 100 when it first holds something
    data_end = max((s.last_valid_index() for s in [P["C"].iloc[:, 0]] + ([assets.iloc[:, 0]] if assets is not None else [])
                    if s.last_valid_index() is not None), default=None)
    if log and data_end is not None:                   # the latest choice uses data to this date, not the month end
        log[-1]["data_to"] = pd.Timestamp(data_end).date().isoformat()
    ew = (1 + M.pct_change(fill_method=None).mean(axis=1, skipna=True)).cumprod() * 100
    sens = {}

    def check(key, label, s2, sliced=False):
        s2 = s2.iloc[first:] if first is not None and not sliced else s2
        sens[key] = {"label": label, "all": stats(s2), "out_of_sample": stats(s2[s2.index >= sp - pd.offsets.MonthEnd(1)])}
    # checks only: shown next to the fixed rules, never used to pick them
    for lb in (12, 24, 60):
        check(f"lookback_{lb}m", f"{lb}-month lookback", walk_forward(M, crypto, lookback=lb, min_hist=min(SEL["min_hist"], lb))[0])
    check("switch_cost_1pct", "1% switch cost", walk_forward(M, crypto, switch_cost=0.01)[0])
    check("top_2", "Best 2, not 3", walk_forward(M, crypto, top=2)[0])
    check("top_5", "Best 5, not 3", walk_forward(M, crypto, top=5)[0])
    check("after_tax", "After 20.8% tax", after_tax(sel), sliced=True)
    srs = [r["all"].get("sharpe") for r in rows if r["all"].get("sharpe") is not None]
    best = max(rows, key=lambda r: r["all"].get("sharpe") or -9)
    best_r = M[best["id"]].pct_change(fill_method=None).dropna()
    dsr = deflated_sharpe(best_r - (1.06 ** (1 / 12) - 1), len(srs), float(np.var([x / math.sqrt(12) for x in srs])) if srs else 0.0)

    def cmp(s):
        s = s.dropna()
        return {"all": stats(s), "in_sample": stats(s[s.index < sp]), "out_of_sample": stats(s[s.index >= sp - pd.offsets.MonthEnd(1)])}
    selector = {"settings": SEL, **cmp(sel),
                "beats_nifty_oos": (cmp(sel)["out_of_sample"].get("cagr_pct") or -99) > (cmp(nifty_m)["out_of_sample"].get("cagr_pct") or 99),
                "current": log[-1] if log else None, "recent": log[-12:][::-1],
                "equity": {d.date().isoformat(): round(float(v), 1) for d, v in sel.items()},
                "sensitivity": sens}
    out = {"strategies": sorted(rows, key=lambda r: -(r["out_of_sample"].get("sharpe") or -9)),
           "selector": selector,
           "equal_weight_all": cmp(ew),
           "nifty": {**cmp(nifty_m), "equity": {d.date().isoformat(): round(float(v / nifty_m.dropna().iloc[0] * 100), 1)
                                                for d, v in nifty_m.dropna().items()}},
           "best_in_hindsight": {"id": best["id"], "label": best["label"], "sharpe": best["all"].get("sharpe"),
                                 "deflated_sharpe_prob": dsr,
                                 "note": "Probability that the best full-period Sharpe is real after allowing for how many strategies were tried."},
           "current_allocations": current,
           "current_holdings": holdings,
           "n_strategies": len(rows), "oos_start": sp.date().isoformat(),
           "notes": ["Every strategy uses its published textbook settings; none was tuned to this data.",
                     "Stock strategies trade ₹35,000 with whole shares and the app's costs; asset strategies pay 0.2% per unit of turnover.",
                     "Global assets are in rupees; global and sector indices exclude dividends and fund fees (understates buy-and-hold by ~1–2% a year). Debt/cash = 6% a year.",
                     "The after-tax check charges 20.8% (20% short-term capital gains + 4% cess) on each calendar year's gain, losses carried forward. Crypto (30%, losses can't be set off) and debt (slab rate) would be taxed more; the ₹1.25 lakh long-term exemption isn't applied because a monthly switcher rarely holds a year.",
                     "Crypto: at most one of the selector's three slots. Indian tax on crypto (30% + 1% TDS) is not deducted.",
                     "Stock holdings: rule strategies show their backtest's open positions; monthly strategies show the list from the last month end, sized for a fresh ₹35,000 account (15 slots), so it can differ slightly from the backtest's own list.",
                     "Pairs trading uses today's 14 Nifty Bank stocks for every year (banks that left the index earlier are missing, and Yes Bank and Union Bank, added in Dec 2025, count for earlier years too, so the universe is chosen with hindsight). Its short leg is paper only: in India an overnight short needs stock futures (lots far larger than a ₹3,500 leg) or stock lending; borrowing fees and futures margin aren't charged, and share quantities are fractional.",
                     "Fundamentals, ASM/GSM and results dates aren't applied to stock backtests (no point-in-time history)."]}
    print(f"library: {len(rows)} strategies, selector OOS {selector['out_of_sample']} vs Nifty {out['nifty']['out_of_sample']} "
          f"({time.time() - t0:.0f}s)")
    return out
