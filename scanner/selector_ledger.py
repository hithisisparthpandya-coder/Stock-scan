"""Paper ledger for the walk-forward selector (forward test – paper only, no orders, never the live picks).

Follows the selector's month-end choices from library.json with ₹35,000, a third per chosen strategy:
  • Only a finished month's choice counts; the mid-month "if the month ended today" choice is ignored.
    Once a month's choice is taken up it is never revised, even if a later backtest re-ranks it.
  • A choice seen on day D trades at the first daily close after D, so it never uses a price from before it was known.
  • Only finished daily bars are used (dates before today in UTC), so the record is about one day behind.
  • Costs as in the backtest: 0.5% per switched slot, 0.2% of turnover inside each slot. Unlike the backtest, a
    newly chosen strategy pays full entry turnover.
  • Asset strategies are tracked. Monthly stock strategies are tracked with the month-end list library.json gives
    for that month (equal 1/15 shares, ₹35,000 sizing; a share that can't be priced, and empty places, wait in the
    liquid fund), priced from the scan's split-adjusted closes. Rule-based stock strategies are not tracked yet: their
    slot waits in the liquid fund and is marked "untracked".
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd

import jsonsafe
from global_assets import ASSETS
from library import SEL, _monthly, allocation_rules

ASSET_COST = 0.002                    # run_allocation's cost per unit of turnover
# Their price history is re-scaled (dividends / a moving start date), so units are adjusted to match.
RESCALED = {"USBOND", "CASH"}
STK = "STK:"                          # stock prices in the combined frame (split-adjusted, so also re-scaled)
N_HOLD = 15                           # places in a monthly stock strategy (library.build uses n_hold=15)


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


def _plan(month: str, chosen: list, A: pd.DataFrame, lib: dict | None = None) -> list[dict] | None:
    """Target weights per slot from prices up to that month end; None if the prices aren't complete yet."""
    if A.index[-1] < pd.offsets.BDay().rollback(pd.Timestamp(month)) or \
            any(a not in A or pd.isna(A[a].iloc[-1]) for a in ASSETS):
        return None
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
        turnover = sum(abs(s["weights"].get(a, 0) - was.get(a, 0)) for a in set(was) | set(s["weights"]))
        v = total / SEL["top"] * (1 - ASSET_COST * turnover)
        s["hold"] = {a: {"units": v * w / float(A[a][d]), "px": float(A[a][d]), "date": d.date().isoformat()}
                     for a, w in s["weights"].items()}
        s["value"] = round(v, 4)
    led.update(slots=new, month=led["pending"]["month"], pending=None)
    led["log"] = (led["log"] + [{"date": d.date().isoformat(), "month": led["month"], "chosen": [s["id"] for s in new]}])[-36:]


def step(led: dict, lib: dict | None, assets: pd.DataFrame | None, now: pd.Timestamp, capital: float,
         stocks: pd.DataFrame | None = None) -> dict:
    """One evening's update; returns the new ledger. `changed` is text only on the run that first sees a new selection.
    `stocks`: split-adjusted daily closes (date × symbol) for the monthly stock strategies."""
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
            _mark(s, A, d)
        if led["slots"]:
            led["equity"] = sum(s["value"] for s in led["slots"])
        p = led["pending"]
        need = {a for s in p["slots"] for a in s["weights"]} if p else set()
        if p and d > pd.Timestamp(p["decided"]) and all(a in A and pd.notna(A[a][d]) for a in need):
            _trade(led, A, d)
            led["equity"] = sum(s["value"] for s in led["slots"])
            led["started"] = led["started"] or d.date().isoformat()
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
                                    "chosen": ["faber_trend", "all_weather", "mf_rotation"]}]}}
    led: dict = {}
    for d in days:
        led = step(led, lib, A, d.tz_localize("UTC"), 35000)
    return dict(led, demo=True)


def update(path: Path, lib: dict | None, assets: pd.DataFrame | None, capital: float,
           now: pd.Timestamp | None = None, demo: bool = False, stocks: pd.DataFrame | None = None) -> dict:
    led = json.loads(path.read_text()) if path.exists() else {}
    if demo:
        out = _demo()
        if led and not led.get("demo"):
            return out                                               # a local --demo run never touches a real record
    else:
        out = step({} if led.get("demo") else led, None if (lib or {}).get("demo") else lib, assets,
                   now if now is not None else pd.Timestamp.now("UTC"), capital, stocks=stocks)
    path.parent.mkdir(parents=True, exist_ok=True)
    jsonsafe.write(path, out, indent=1)
    return out
