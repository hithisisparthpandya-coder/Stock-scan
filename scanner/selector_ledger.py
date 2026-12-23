"""Paper ledger for the walk-forward selector (forward test – paper only, no orders, never the live picks).

Follows the selector's month-end choices from library.json with ₹35,000, a third per chosen strategy:
  • Only a finished month's choice counts; the mid-month "if the month ended today" choice is ignored.
    Once a month's choice is taken up it is never revised, even if a later backtest re-ranks it.
  • A choice seen on day D trades at the first daily close after D, so it never uses a price from before it was known.
  • Only finished daily bars are used (dates before today in UTC), so the record is about one day behind.
  • Costs as in the backtest: 0.5% per switched slot, 0.2% of turnover inside each slot. Unlike the backtest, a
    newly chosen strategy pays full entry turnover.
  • Asset strategies (sector rotation included) are tracked. Monthly stock strategies are tracked with the month-end list library.json gives
    for that month (equal 1/15 shares, ₹35,000 sizing; a share that can't be priced, and empty places, wait in the
    liquid fund), priced from the scan's split-adjusted closes.
  • Rule-based stock strategies (Turtle, golden cross, RSI-2, Bollinger, NR7) run their own rules inside the slot,
    like a fresh account starting the system: the slot starts in the liquid fund with 5 places of a fifth each; a
    close's entry / exit signals (from the scan's own price history, same textbook rules as the backtest) trade at
    the NEXT close (the backtest trades at the next open), best-ranked entries first, 0.2% per trade. If a re-pick
    keeps the strategy, its positions stay. A day without signals (scan failure) just holds what it has.
  • Turn of the month trades inside the month, so its slot is checked at every close: Nifty if the next session is in
    the window, else the liquid fund; each switch pays 0.2% of turnover, as in the backtest. Nothing trades on an
    exchange holiday (an unchanged Nifty close), so around one a switch can come a day late.
  • The bank pairs strategy runs its own rules inside the slot, like a fresh account starting the system: pairs are
    formed from the last 252 sessions of the scan's closes at the close the slot is taken up (Engle–Granger at 5%,
    the library's own test), then every close: a pair beyond 2σ opens (short the rich bank, long the cheap one,
    a fifth of the slot beta-weighted across the two legs), and closes when its spread is back through 0σ; after
    126 sessions everything is closed and the pairs are formed again. Orders trade at the NEXT close (the backtest
    trades at the next open), 0.2% on each leg. The short leg is paper only. If a re-pick keeps it, its trades stay.
  • The app's swing funnels are not tracked yet: their slot waits in the liquid fund and is marked "untracked".
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

import jsonsafe
from global_assets import ASSETS, SECTORS
from library import (NIFTY_BANK, PAIRS, RULE_IDS, SEL, SIGNAL_SLOTS, _monthly, allocation_rules, form_pairs,
                     turn_of_month_next)

ASSET_COST = 0.002                    # run_allocation's cost per unit of turnover
# Their price history is re-scaled (dividends / a moving start date), so units are adjusted to match.
RESCALED = {"USBOND", "CASH"}
STK = "STK:"                          # stock prices in the combined frame (split-adjusted, so also re-scaled)
DAILY = {"turn_of_month": turn_of_month_next}     # rules that switch inside the month: Nifty closes → next session's weights
N_HOLD = 15                           # places in a monthly stock strategy (library.build uses n_hold=15)
PAIRS_ID = "pairs_banks"


def official_choice(lib: dict) -> tuple[str, list] | None:
    """(month end, chosen ids) of the newest finished month in library.json."""
    for e in (lib.get("selector") or {}).get("recent", []):          # newest first
        if e.get("latest"):
            me = pd.Timestamp(e["month"])
            last_weekday = pd.offsets.BDay().rollback(me)
            made = pd.Timestamp(lib["generated_at"]).tz_localize(None).normalize()
            if made <= me or pd.Timestamp(e.get("data_to") or 0) < last_weekday:
                continue
        return e["month"], list(e["chosen"])
    return None


def _label(sid: str | None, lib: dict | None = None) -> str:
    rules = allocation_rules()
    if sid is None:
        return "Liquid fund"
    if sid in rules:
        return rules[sid][0]
    return next((r["label"] for r in (lib or {}).get("strategies", []) if r.get("id") == sid), sid)


def _stock_slot(sid: str, month: str, lib: dict | None, A: pd.DataFrame) -> dict | None:
    """Weights for a monthly stock strategy from its list for that month end, or None if there isn't one."""
    h = ((lib or {}).get("current_holdings") or {}).get(sid)
    if not h or h.get("kind") != "monthly":
        return None
    m = pd.Timestamp(month).to_period("M")
    if h.get("picked_on") and pd.Timestamp(h["picked_on"]).to_period("M") == m:
        cash, rows = h["cash"], h["hold"]
    elif pd.Timestamp(h["as_of"]).to_period("M") == m:            # built on the month's last bar: today's list is it
        cash, rows = h["cash_today"], h["today"]
    else:
        return None
    if cash:
        return {"weights": {"CASH": 1.0}, "stocks": [], "missing": []}
    have = lambda sym: STK + sym in A and A[STK + sym].loc[:month].notna().any()
    stocks = [r["symbol"] for r in rows if have(r["symbol"])]
    w = {STK + sym: 1 / N_HOLD for sym in stocks}
    if len(stocks) < N_HOLD:
        w["CASH"] = 1 - len(stocks) / N_HOLD
    return {"weights": w, "stocks": stocks, "missing": [r["symbol"] for r in rows if not have(r["symbol"])]}


def _daily_weights(sid: str, A: pd.DataFrame, d: pd.Timestamp, now: dict) -> dict:
    """What a daily rule holds from this close on; `now` is kept on a day the exchange was shut."""
    n = A["NIFTY"].loc[:d].dropna()
    if len(n) < 2 or n.index[-1] != d or n.iloc[-1] == n.iloc[-2]:
        return now
    return DAILY[sid](n)


def _daily_switch(slot: dict, A: pd.DataFrame, d: pd.Timestamp) -> None:
    """Move a daily rule's slot at this close if its target for the next session changed."""
    was, w = slot["weights"], _daily_weights(slot["id"], A, d, slot["weights"])
    if w == was:
        return
    v = slot["value"] * (1 - ASSET_COST * sum(abs(w.get(a, 0) - was.get(a, 0)) for a in set(w) | set(was)))
    slot["hold"] = {a: {"units": v * x / float(A[a][d]), "px": float(A[a][d]), "date": d.date().isoformat()}
                    for a, x in w.items()}
    slot.update(weights=w, value=round(v, 4))


def _plan(month: str, chosen: list, A: pd.DataFrame, lib: dict | None = None) -> list[dict] | None:
    """Target weights per slot from prices up to that month end; None if the prices aren't complete yet."""
    needed = [*ASSETS, *(SECTORS if "sector_rotation" in chosen else ())]
    if A.index[-1] < pd.offsets.BDay().rollback(pd.Timestamp(month)) or \
            any(a not in A or pd.isna(A[a].iloc[-1]) for a in needed):
        return None
    if "pe_bands" in chosen and A.index[-1] < pd.Timestamp(month) + 7 * pd.offsets.BDay():
        pe = A["NIFTY_PE"].loc[:month].dropna() if "NIFTY_PE" in A else pd.Series(dtype=float)
        if pe.empty or pe.index[-1].to_period("M") != pd.Period(month, freq="M"):
            return None              # that month's P/E isn't in yet: wait up to 7 sessions, then the rule's own fallback
    M, rules, slots = _monthly(A.loc[:month]), allocation_rules(), []
    for sid in (list(chosen) + [None] * SEL["top"])[: SEL["top"]]:
        w = rules[sid][3](M, len(M) - 1) if sid in rules else None
        st = _stock_slot(sid, month, lib, A) if sid is not None and sid not in rules else None
        if st:
            w = st["weights"]
        nd = 12 if st else 6                                         # 1/15 shares must still add up to the whole slot
        s = {"id": sid, "label": _label(sid, lib), "weights": {a: round(float(x), nd) for a, x in (w or {"CASH": 1.0}).items()}}
        if st:
            s["stocks"] = st["stocks"]
            if st["missing"]:
                s["missing"] = st["missing"]
        elif sid in RULE_IDS:
            s.update(stocks=[], rule={"slots": SIGNAL_SLOTS, "since": {}, "orders": None})
        elif sid == PAIRS_ID:
            s.update(stocks=[], pairs={"slots": PAIRS["slots"], "formed": None, "sessions": 0, "list": [], "open": [],
                                       "orders": None})
        elif sid in DAILY:
            s.update(daily=True, weights=_daily_weights(sid, A, A.index[-1], {"CASH": 1.0}))
        elif sid is not None and sid not in rules:
            s["untracked"] = True
        slots.append(s)
    return slots


def _mark(slot: dict, A: pd.DataFrame, d: pd.Timestamp):
    for a, h in slot["hold"].items():
        px = A[a].get(d) if a in A else None
        if px is None or pd.isna(px):
            continue                                                 # no price: keep the last known value
        if a in RESCALED or a.startswith(STK):
            base = A[a].asof(pd.Timestamp(h["date"]))
            if base > 0:
                h["units"] *= h["px"] / base
        h["px"], h["date"] = float(px), d.date().isoformat()
    slot["value"] = round(sum(h["units"] * h["px"] for h in slot["hold"].values()), 4)


def _trade(led: dict, A: pd.DataFrame, d: pd.Timestamp) -> None:
    new, old = led["pending"]["slots"], {s["id"]: s for s in led["slots"] if s["id"]}
    ids = {s["id"] for s in new if s["id"]}
    total = led["equity"] * (1 - SEL["switch_cost"] * len(ids ^ set(old)) / 2 / SEL["top"])
    # a slot that was and stays in the liquid fund pays nothing
    spare = [s for s in led["slots"] if not s["id"]]
    for s in new:
        prev = old.get(s["id"]) if s["id"] else (spare.pop() if spare else None)
        was = prev["weights"] if prev else {}
        if s.get("daily"):                                           # today's target, not the one when it was chosen
            s["weights"] = _daily_weights(s["id"], A, d, was or {"CASH": 1.0})
        turnover = sum(abs(s["weights"].get(a, 0) - was.get(a, 0)) for a in set(was) | set(s["weights"]))
        kind = "rule" if s.get("rule") is not None else "pairs" if s.get("pairs") is not None else None
        if kind and prev and prev.get(kind) is not None and prev["value"] > 0:
            k = total / SEL["top"] / prev["value"]                   # same rule strategy kept: positions stay, resized
            k *= 1 - ASSET_COST * abs(k - 1)
            st = copy.deepcopy(prev[kind])
            for t in st.get("open", []) if kind == "pairs" else []:
                t.update(qa=t["qa"] * k, qb=t["qb"] * k, slot=t["slot"] * k)
            s.update({kind: st}, stocks=list(prev["stocks"]), weights=dict(prev["weights"]),
                     hold={a: dict(h, units=h["units"] * k) for a, h in prev["hold"].items()},
                     value=round(prev["value"] * k, 4))
            continue
        v = total / SEL["top"] * (1 - ASSET_COST * turnover)
        s["hold"] = {a: {"units": v * w / float(A[a][d]), "px": float(A[a][d]), "date": d.date().isoformat()}
                     for a, w in s["weights"].items()}
        s["value"] = round(v, 4)
    led.update(slots=new, month=led["pending"]["month"], pending=None)
    led["log"] = (led["log"] + [{"date": d.date().isoformat(), "month": led["month"], "chosen": [s["id"] for s in new]}])[-36:]


def _rule_execute(slot: dict, A: pd.DataFrame, d: pd.Timestamp) -> None:
    """Carry out the slot's orders from an earlier close at this close (sells first, then buys)."""
    r, hold = slot["rule"], slot["hold"]
    o = r.get("orders")
    if not o or pd.Timestamp(o["date"]) >= d:
        return
    px = lambda sym: A[STK + sym].get(d) if STK + sym in A else None
    ok = lambda x: x is not None and pd.notna(x) and x > 0
    cash = hold.setdefault("CASH", {"units": 0.0, "px": float(A["CASH"][d]), "date": d.date().isoformat()})
    keep = []
    for sym in o["sell"]:
        h, p = hold.get(STK + sym), px(sym)
        if h is None:
            continue
        if not ok(p):
            keep.append(sym)                                         # no price today: sell at the next close that has one
            continue
        cash["units"] += h["units"] * float(p) * (1 - ASSET_COST) / cash["px"]
        del hold[STK + sym]
        r["since"].pop(sym, None)
    _mark(slot, A, d)
    for sym in o["buy"]:
        p = px(sym)
        if len(r["since"]) >= r["slots"] or sym in r["since"] or not ok(p):
            continue
        amt = min(slot["value"] / r["slots"], cash["units"] * cash["px"])
        if amt < 1:
            continue
        cash["units"] -= amt / cash["px"]
        hold[STK + sym] = {"units": amt * (1 - ASSET_COST) / float(p), "px": float(p), "date": d.date().isoformat()}
        r["since"][sym] = d.date().isoformat()
        _mark(slot, A, d)
    r["orders"] = {"date": o["date"], "buy": [], "sell": keep} if keep else None
    slot["stocks"] = sorted(r["since"], key=lambda x: (r["since"][x], x))
    slot["weights"] = {a: round(h["units"] * h["px"] / slot["value"], 6) for a, h in hold.items()} if slot["value"] else {"CASH": 1.0}


def _rule_orders(slot: dict, sig: dict | None, d: pd.Timestamp) -> None:
    """This close's signals → orders for the next close."""
    if not sig or d not in sig["entry"].index:
        return
    r = slot["rule"]
    idx = sig["entry"].index
    held = list(r["since"])
    pend = set((r.get("orders") or {}).get("sell", []))
    sell = sorted(pend | {s for s in held if (s in sig["exit"].columns and bool(sig["exit"].at[d, s])) or
                          (sig.get("max_hold") and idx.get_loc(d) - idx.searchsorted(pd.Timestamp(r["since"][s])) >= sig["max_hold"])})
    free = r["slots"] - len(held) + len(sell)
    buy = []
    if free > 0:
        row = sig["entry"].loc[d]
        cand = [s for s in row.index[row.values] if s not in r["since"]]
        rk = sig["rank"].loc[d].reindex(cand).fillna(-1e18)
        buy = sorted(cand, key=lambda s: (-rk[s], s))[:free]
    r["orders"] = {"date": d.date().isoformat(), "buy": buy, "sell": sell} if buy or sell else None


def _pairs_mark(slot: dict, A: pd.DataFrame, d: pd.Timestamp) -> None:
    """Mark a pairs slot; a re-scaled (split-adjusted) history re-scales each trade's share counts with the holding."""
    k = {}
    for a, h in slot["hold"].items():
        if a.startswith(STK) and pd.notna(A[a].get(d) if a in A else None):
            base = A[a].asof(pd.Timestamp(h["date"]))
            k[a[len(STK):]] = h["px"] / base if base > 0 else 1.0
    _mark(slot, A, d)
    for t in slot["pairs"]["open"]:
        t["qa"] *= k.get(t["a"], 1.0)
        t["qb"] *= k.get(t["b"], 1.0)


def _pairs_px(A: pd.DataFrame, sym: str, d: pd.Timestamp):
    p = A[STK + sym].get(d) if STK + sym in A else None
    return float(p) if p is not None and pd.notna(p) and p > 0 else None


def _pairs_hold(slot: dict, A: pd.DataFrame, d: pd.Timestamp) -> None:
    """Net share counts per bank from the open trades (two pairs can share a bank), cash kept as is."""
    hold = {"CASH": slot["hold"]["CASH"]}
    for t in slot["pairs"]["open"]:
        for sym, q in ((t["a"], t["qa"]), (t["b"], t["qb"])):
            h = hold.setdefault(STK + sym, dict(slot["hold"].get(STK + sym) or
                                                {"px": _pairs_px(A, sym, d), "date": d.date().isoformat()}, units=0.0))
            h["units"] += q
    slot["hold"] = hold
    slot["value"] = round(sum(h["units"] * h["px"] for h in hold.values()), 4)
    slot["stocks"] = sorted({x for t in slot["pairs"]["open"] for x in (t["a"], t["b"])})
    slot["weights"] = {a: round(h["units"] * h["px"] / slot["value"], 6) for a, h in hold.items()} if slot["value"] else {"CASH": 1.0}


def _pairs_execute(slot: dict, A: pd.DataFrame, d: pd.Timestamp) -> None:
    """Carry out a pairs slot's orders from an earlier close at this close: closes first, then opens."""
    pr = slot["pairs"]
    o = pr.get("orders")
    if not o or pd.Timestamp(o["date"]) >= d:
        return
    cash = slot["hold"].setdefault("CASH", {"units": 0.0, "px": float(A["CASH"][d]), "date": d.date().isoformat()})
    keep = []
    for a, b in o["close"]:
        t = next((x for x in pr["open"] if (x["a"], x["b"]) == (a, b)), None)
        if t is None:
            continue
        pa, pb = _pairs_px(A, a, d), _pairs_px(A, b, d)
        if pa is None or pb is None:
            keep.append([a, b])                                      # no price today: close at the next close that has one
            continue
        got = t["qa"] * pa + t["qb"] * pb - ASSET_COST * (abs(t["qa"]) * pa + abs(t["qb"]) * pb)
        cash["units"] += got / cash["px"]
        pr["open"].remove(t)
    _pairs_hold(slot, A, d)
    base = slot["value"]                                             # each pair gets a fifth of the slot before opens
    for x in o["open"]:
        pa, pb = _pairs_px(A, x["a"], d), _pairs_px(A, x["b"], d)
        if len(pr["open"]) >= pr["slots"] or any((t["a"], t["b"]) == (x["a"], x["b"]) for t in pr["open"]) \
                or pa is None or pb is None:
            continue
        sz, side, beta = base / pr["slots"], x["side"], x["beta"]
        qa, qb = side * sz / (1 + beta) / pa, -side * sz * beta / (1 + beta) / pb
        cash["units"] -= (qa * pa + qb * pb + ASSET_COST * (abs(qa) * pa + abs(qb) * pb)) / cash["px"]
        pr["open"].append({"a": x["a"], "b": x["b"], "alpha": x["alpha"], "beta": beta, "sd": x["sd"], "side": side,
                           "qa": qa, "qb": qb, "slot": sz, "since": d.date().isoformat(), "z_entry": x["z"], "missing": 0,
                           "long": x["a"] if side > 0 else x["b"], "short": x["b"] if side > 0 else x["a"]})
    pr["orders"] = {"date": o["date"], "open": [], "close": keep} if keep else None
    _pairs_hold(slot, A, d)


def _pairs_z(p: dict, A: pd.DataFrame, d: pd.Timestamp):
    pa, pb = _pairs_px(A, p["a"], d), _pairs_px(A, p["b"], d)
    if pa is None or pb is None:
        return None
    return (np.log(pa) - p["alpha"] - p["beta"] * np.log(pb)) / p["sd"]


def _pairs_orders(slot: dict, A: pd.DataFrame, d: pd.Timestamp) -> None:
    """This close's spreads → orders for the next close (as library.run_pairs, which trades at the next open)."""
    banks = [b for b in NIFTY_BANK if STK + b in A]
    if not banks or A.loc[d, [STK + b for b in banks]].isna().all():
        return                                                       # not an NSE session (or no stock prices today)
    pr = slot["pairs"]
    pend = [list(x) for x in (pr.get("orders") or {}).get("close", [])]
    if pr["formed"] is not None:
        pr["sessions"] += 1
    if pr["formed"] is None or pr["sessions"] >= PAIRS["trading"]:
        L = A.loc[:d, [STK + b for b in banks]].dropna(how="all").iloc[-PAIRS["formation"]:]
        if len(L) < PAIRS["formation"]:
            return                                                   # not enough history yet: try again next close
        L = np.log(L.where(L > 0)).rename(columns=lambda c: c[len(STK):])
        close = pend + [[t["a"], t["b"]] for t in pr["open"] if [t["a"], t["b"]] not in pend]
        pr.update(list=[{k: (round(v, 10) if isinstance(v, float) else v) for k, v in p.items()} for p in form_pairs(L)],
                  formed=d.date().isoformat(), sessions=0,
                  orders={"date": d.date().isoformat(), "open": [], "close": close} if close else None)
        return
    close = list(pend)
    for t in pr["open"]:
        z = _pairs_z(t, A, d)
        t["missing"] = 0 if z is not None else t["missing"] + 1
        t["z"] = round(float(z), 2) if z is not None else t.get("z")
        if [t["a"], t["b"]] not in close and (t["missing"] > 5 or (z is not None and (
                (t["side"] < 0 and z <= PAIRS["exit_z"]) or (t["side"] > 0 and z >= PAIRS["exit_z"])))):
            close.append([t["a"], t["b"]])
    free = pr["slots"] - len(pr["open"]) + len(close)
    held = {(t["a"], t["b"]) for t in pr["open"]}
    cand = []
    for p in pr["list"]:
        z = _pairs_z(p, A, d)
        p["z"] = round(float(z), 2) if z is not None else None
        if (p["a"], p["b"]) not in held and z is not None and abs(z) > PAIRS["entry_z"]:
            cand.append({"a": p["a"], "b": p["b"], "alpha": p["alpha"], "beta": p["beta"], "sd": p["sd"],
                         "side": -1 if z > 0 else 1, "z": round(float(z), 2)})
    opn = sorted(cand, key=lambda x: -abs(x["z"]))[:max(0, free)]
    pr["orders"] = {"date": d.date().isoformat(), "open": opn, "close": close} if opn or close else None


def wanted_rules(led: dict, lib: dict | None) -> set:
    """Rule strategies the ledger holds, is about to hold, or the latest finished month chose."""
    ids = {s["id"] for s in (led.get("slots") or []) + ((led.get("pending") or {}).get("slots") or [])}
    pick = official_choice(lib) if lib else None
    return (ids | set(pick[1] if pick else [])) & set(RULE_IDS)


def rule_signals(P: dict, f: dict, cfg: dict, ids) -> dict:
    """The library's textbook entry / exit / rank arrays for the given rule strategies, as date × symbol frames."""
    from library import signal_rules
    C = P["C"]
    liquid = ((f["avgturn20"] >= cfg["min_turnover_cr"]) & (C >= cfg["min_price"]) & (f["days"] >= 200)).values
    fr = lambda x: pd.DataFrame(x, index=C.index, columns=C.columns)
    return {sid: {"entry": fr(r["entry"] & liquid), "exit": fr(r["exit"]), "rank": fr(r["rank"]), "max_hold": r.get("max_hold")}
            for sid, r in signal_rules(P, f, cfg).items() if sid in ids}


def step(led: dict, lib: dict | None, assets: pd.DataFrame | None, now: pd.Timestamp, capital: float,
         stocks: pd.DataFrame | None = None, rules: dict | None = None) -> dict:
    """One evening's update; returns the new ledger. `changed` is text only on the run that first sees a new selection.
    `stocks`: split-adjusted daily closes (date × symbol) for the stock strategies.
    `rules`: {rule strategy id: rule_signals() entry} for the rule strategies the ledger needs."""
    led = copy.deepcopy(led) or {"demo": False, "started": None, "last_date": None, "capital": capital, "equity": float(capital),
                                 "return_pct": 0.0, "nifty_return_pct": None, "nifty0": None, "month": None, "slots": [],
                                 "pending": None, "log": [], "equity_curve": {}}
    led["changed"] = None
    if assets is None:
        return led
    today = now.tz_convert("UTC").tz_localize(None).normalize()
    A = assets[assets.index < today]
    if A.empty:
        return led
    if stocks is not None and len(stocks):
        S = stocks[stocks.index < today].add_prefix(STK)
        A = A.join(S.reindex(A.index), how="left")
    last = pd.Timestamp(led["last_date"]) if led["last_date"] else A.index[-1]
    for d in A.index[A.index > last]:
        for s in led["slots"]:
            if s.get("pairs") is not None:
                _pairs_mark(s, A, d)
                _pairs_execute(s, A, d)
                continue
            _mark(s, A, d)
            if s.get("rule") is not None:
                _rule_execute(s, A, d)
        if led["slots"]:
            led["equity"] = sum(s["value"] for s in led["slots"])
        p = led["pending"]
        need = {a for s in p["slots"] for a in s["weights"]} if p else set()
        if p and any(s.get("daily") for s in p["slots"]):
            need |= {"NIFTY", "CASH"}
        if p and d > pd.Timestamp(p["decided"]) and all(a in A and pd.notna(A[a][d]) for a in need):
            _trade(led, A, d)
            led["equity"] = sum(s["value"] for s in led["slots"])
            led["started"] = led["started"] or d.date().isoformat()
        for s in led["slots"]:
            if s.get("daily"):
                _daily_switch(s, A, d)
        if led["slots"]:
            led["equity"] = sum(s["value"] for s in led["slots"])
        for s in led["slots"]:
            if s.get("rule") is not None:
                _rule_orders(s, (rules or {}).get(s["id"]), d)
            elif s.get("pairs") is not None:
                _pairs_orders(s, A, d)
        led["equity"] = round(led["equity"], 2)
        if led["started"]:
            led["equity_curve"][d.date().isoformat()] = led["equity"]
            n = A["NIFTY"][d] if "NIFTY" in A else float("nan")
            if pd.notna(n):
                led["nifty0"] = led["nifty0"] or float(n)
                led["nifty_return_pct"] = round((float(n) / led["nifty0"] - 1) * 100, 2)
        last = d
    led["last_date"] = last.date().isoformat()
    led["return_pct"] = round((led["equity"] / led["capital"] - 1) * 100, 2)

    pick = official_choice(lib) if lib else None
    known = (led["pending"] or led).get("month")
    if pick and (known is None or pick[0] > known):
        slots = _plan(*pick, A, lib)
        if slots:
            held = {s["id"] for s in (led["pending"] or led)["slots"]}
            if not held or held != {s["id"] for s in slots}:
                led["changed"] = " · ".join(s["label"] for s in slots)
            led["pending"] = {"month": pick[0], "decided": today.date().isoformat(), "slots": slots}
    return led


def _demo() -> dict:
    from global_assets import demo_assets
    A = demo_assets()
    days = A.index[-40:]
    lib = {"generated_at": days[0].isoformat(),
           "selector": {"recent": [{"month": (days[0] - pd.offsets.MonthEnd(1)).date().isoformat(),
                                    "chosen": ["faber_trend", "turtle55", "mf_rotation"]}]}}
    import numpy as np
    syms = ["DEMOA", "DEMOB", "DEMOC", "DEMOD", "DEMOE", "DEMOF"]
    S = pd.DataFrame({x: 100 * (1 + (k - 2) * .001) ** np.arange(len(A)) for k, x in enumerate(syms)}, index=A.index)
    z = pd.DataFrame(False, index=S.index, columns=syms)
    en, ex = z.copy(), z.copy()
    en.loc[days[5], syms[:3]] = en.loc[days[15], syms[3:5]] = en.loc[days[-2], syms[5]] = True
    ex.loc[days[25], syms[1]] = ex.loc[days[-2], syms[0]] = True
    rk = pd.DataFrame(1.0, index=S.index, columns=syms)
    sig = {"turtle55": {"entry": en, "exit": ex, "rank": rk, "max_hold": None}}
    led: dict = {}
    for d in days:
        led = step(led, lib, A, d.tz_localize("UTC"), 35000, stocks=S, rules=sig)
    return dict(led, demo=True)


def update(path: Path, lib: dict | None, assets: pd.DataFrame | None, capital: float,
           now: pd.Timestamp | None = None, demo: bool = False, stocks: pd.DataFrame | None = None,
           rule_source=None) -> dict:
    """`rule_source(ids)` → rule_signals for those ids; called only when the ledger needs a rule strategy."""
    led = json.loads(path.read_text()) if path.exists() else {}
    if demo:
        out = _demo()
        if led and not led.get("demo"):
            return out                                               # a local --demo run never touches a real record
    else:
        led, lib = ({} if led.get("demo") else led), (None if (lib or {}).get("demo") else lib)
        need = wanted_rules(led, lib) if rule_source is not None and assets is not None else set()
        out = step(led, lib, assets, now if now is not None else pd.Timestamp.now("UTC"), capital, stocks=stocks,
                   rules=rule_source(need) if need else None)
    path.parent.mkdir(parents=True, exist_ok=True)
    jsonsafe.write(path, out, indent=1)
    return out
