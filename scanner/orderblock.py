"""Order-block zones and strength boards on DAILY candles (research d – test only, never live picks).

Rules are taken from what order-block.com publishes, moved from 5-minute to daily candles. They were
written down before any test was run and are not tuned:

  Swing high / low   a bar whose high (low) is above (below) the 2 bars on each side; known 2 bars later.
  Break of structure a close above the latest known swing high (bullish) – wicks don't count.
  Order block        the last red candle before that move (bullish); its high–low range is the zone.
                     The move must start within 10 bars of the block.
  Displacement       the move must be fast: a fair-value gap (low[t] > high[t-2]) in the last 3 bars, or
                     a close at least 1 ATR above the zone.
  Entry signal       the FIRST time price comes back into the zone (low ≤ zone top) without closing below
                     it, within 20 bars. A close below the zone kills it. Bought at the next open.
  Stop               just below the zone (the far edge, minus the usual 0.5% buffer).
  Target shown       the highest high since the break (R1) – the backtest itself uses the normal exits.
  Bearish zones      mirror image (last green candle before a break of a swing low); shown in the app
                     only, because a cash account can't short.

Strength (their board's formula, daily): (close − open) / average daily range of the last 50 sessions,
counted only when the move is one-sided – the distance travelled on one side of the open is more than
twice the distance on the other side. Otherwise the score is 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OB = {"swing": 2, "max_move_bars": 10, "zone_life": 20, "fvg_lookback": 3, "adr_days": 50, "one_side": 2.0}


def swing_levels(H: pd.DataFrame, L: pd.DataFrame, k: int = OB["swing"]):
    """Latest swing-high and swing-low levels known on each day (no look-ahead: a swing at bar t is
    only known at bar t+k)."""
    Hk, Lk = H.shift(k), L.shift(k)
    hi = pd.DataFrame(True, index=H.index, columns=H.columns)
    lo = hi.copy()
    for j in range(1, k + 1):
        hi &= (Hk > H.shift(k + j)) & (Hk > H.shift(k - j))
        lo &= (Lk < L.shift(k + j)) & (Lk < L.shift(k - j))
    return Hk.where(hi).ffill(), Lk.where(lo).ffill()


def _last_index(mask: np.ndarray) -> np.ndarray:
    """For each day and column, the row index of the latest True at or before that day (NaN if none)."""
    idx = np.where(mask, np.arange(mask.shape[0])[:, None], np.nan)
    return pd.DataFrame(idx).ffill().values


def compute(P: dict, f: dict, cfg: dict) -> dict:
    """Returns DataFrames ob_sig / ob_bot / ob_top / ob_tgt (bullish first-retest signals) and `zones`,
    each stock's latest bullish and bearish zone as of the last day (for the app)."""
    O, H, L, C = (P[k] for k in ("O", "H", "L", "C"))
    idx, cols = C.index, C.columns
    o, h, l, c = O.values, H.values, L.values, C.values
    atr = f["atr14"].reindex(index=idx, columns=cols).values
    sh, sl = (x.values for x in swing_levels(H, L))
    T, N = c.shape
    ar = np.arange(N)
    with np.errstate(invalid="ignore"):
        last_red, last_green = _last_index(c < o), _last_index(c > o)
        fvg_up = np.zeros_like(c, dtype=bool)
        fvg_dn = np.zeros_like(c, dtype=bool)
        fvg_up[2:] = l[2:] > h[:-2]
        fvg_dn[2:] = h[2:] < l[:-2]

    sig = np.zeros((T, N), dtype=bool)
    s_bot, s_top, s_tgt = (np.full((T, N), np.nan) for _ in range(3))
    nan = lambda: np.full(N, np.nan)
    # active (untested) zones
    zt, zb, zborn, zpk = nan(), nan(), nan(), nan()            # bullish
    bt_, bb, bborn, btr = nan(), nan(), nan(), nan()           # bearish
    # latest zone of each side for display: top, bottom, born, extreme since, status (0 fresh, 1 retested, 2 broken)
    last = {s: {k: nan() for k in ("top", "bot", "born", "ext", "status", "touched")} for s in ("bull", "bear")}
    life, mv, fl = OB["zone_life"], OB["max_move_bars"], OB["fvg_lookback"]

    def gather(arr, k_idx, ok):
        out = np.full(N, np.nan)
        out[ok] = arr[k_idx[ok].astype(int), ar[ok]]
        return out

    with np.errstate(invalid="ignore"):
        for i in range(max(5, OB["swing"] * 2 + 1), T):
            hi_, lo_, cl = h[i], l[i], c[i]
            # --- bullish: test the active zone against today's bar
            act = ~np.isnan(zt)
            touch = act & (lo_ <= zt)
            broken = act & (cl < zb)
            hit = touch & ~broken
            sig[i], s_bot[i], s_top[i], s_tgt[i] = hit, np.where(hit, zb, np.nan), np.where(hit, zt, np.nan), np.where(hit, zpk, np.nan)
            Lb = last["bull"]
            Lb["status"] = np.where(hit & (Lb["born"] == zborn), 1, Lb["status"])
            Lb["touched"] = np.where(hit & (Lb["born"] == zborn), i, Lb["touched"])
            Lb["status"] = np.where(~np.isnan(Lb["top"]) & (Lb["status"] != 2) & (cl < Lb["bot"]), 2, Lb["status"])
            Lb["ext"] = np.where(~np.isnan(Lb["top"]) & (Lb["status"] == 0), np.fmax(Lb["ext"], hi_), Lb["ext"])
            done = touch | broken | (act & (i - zborn >= life))
            zt[done] = zb[done] = zborn[done] = zpk[done] = np.nan
            zpk = np.where(~np.isnan(zt), np.fmax(zpk, hi_), zpk)
            # --- bullish: new break of structure
            lvl, lvl_prev = sh[i - 1], sh[i - 1]
            bos = (cl > lvl) & (c[i - 1] <= lvl_prev)
            k = last_red[i - 1]
            ok = bos & ~np.isnan(k) & (i - np.nan_to_num(k, nan=-1e9) <= mv)
            top, bot = gather(h, k, ok), gather(l, k, ok)
            disp = fvg_up[max(0, i - fl + 1): i + 1].any(axis=0) | ((cl - top) >= atr[i])
            new = ok & disp & (cl > top) & (bot > 0)
            zt, zb = np.where(new, top, zt), np.where(new, bot, zb)
            zborn, zpk = np.where(new, i, zborn), np.where(new, hi_, zpk)
            for key, val in (("top", top), ("bot", bot), ("born", np.full(N, i)), ("ext", hi_), ("status", np.zeros(N)), ("touched", nan())):
                Lb[key] = np.where(new, val, Lb[key])

            # --- bearish (display only)
            act = ~np.isnan(bb)
            touch = act & (hi_ >= bb)
            broken = act & (cl > bt_)
            Ls = last["bear"]
            Ls["status"] = np.where(touch & ~broken & (Ls["born"] == bborn), 1, Ls["status"])
            Ls["touched"] = np.where(touch & ~broken & (Ls["born"] == bborn), i, Ls["touched"])
            Ls["status"] = np.where(~np.isnan(Ls["top"]) & (Ls["status"] != 2) & (cl > Ls["top"]), 2, Ls["status"])
            Ls["ext"] = np.where(~np.isnan(Ls["top"]) & (Ls["status"] == 0), np.fmin(Ls["ext"], lo_), Ls["ext"])
            done = touch | broken | (act & (i - bborn >= life))
            bt_[done] = bb[done] = bborn[done] = btr[done] = np.nan
            btr = np.where(~np.isnan(bb), np.fmin(btr, lo_), btr)
            lvl = sl[i - 1]
            bos = (cl < lvl) & (c[i - 1] >= lvl)
            k = last_green[i - 1]
            ok = bos & ~np.isnan(k) & (i - np.nan_to_num(k, nan=-1e9) <= mv)
            top, bot = gather(h, k, ok), gather(l, k, ok)
            disp = fvg_dn[max(0, i - fl + 1): i + 1].any(axis=0) | ((bot - cl) >= atr[i])
            new = ok & disp & (cl < bot)
            bt_, bb = np.where(new, top, bt_), np.where(new, bot, bb)
            bborn, btr = np.where(new, i, bborn), np.where(new, lo_, btr)
            for key, val in (("top", top), ("bot", bot), ("born", np.full(N, i)), ("ext", lo_), ("status", np.zeros(N)), ("touched", nan())):
                Ls[key] = np.where(new, val, Ls[key])

    df = lambda a: pd.DataFrame(a, index=idx, columns=cols)
    zones = {}
    st_name = {0: "fresh", 1: "retested", 2: "broken"}
    for j, sym in enumerate(cols):
        z = {}
        for side in ("bull", "bear"):
            Z = last[side]
            if np.isnan(Z["top"][j]) or T - 1 - Z["born"][j] > 60:
                continue
            z[side] = {"top": round(float(Z["top"][j]), 2), "bot": round(float(Z["bot"][j]), 2),
                       "born": idx[int(Z["born"][j])].date().isoformat(),
                       "ext": round(float(Z["ext"][j]), 2), "status": st_name[int(Z["status"][j])],
                       "touched": None if np.isnan(Z["touched"][j]) else idx[int(Z["touched"][j])].date().isoformat(),
                       "age": int(T - 1 - Z["born"][j])}
        if z:
            zones[sym] = z
    return {"ob_sig": df(sig), "ob_bot": df(s_bot), "ob_top": df(s_top), "ob_tgt": df(s_tgt), "zones": zones}


# ---------------------------------------------------------------- strength board
def strength(o, h, l, last, adr, one_side: float = OB["one_side"]):
    """OrderBlock-style one-directional strength. Works on scalars, numpy arrays or pandas Series.
    + for a one-sided up move, − for a one-sided down move, 0 when the day has gone both ways."""
    up, dn, mv = h - o, o - l, last - o
    bull = (mv > 0) & (up > one_side * dn)
    bear = (mv < 0) & (dn > one_side * up)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(bull | bear, mv / adr, 0.0)
    return np.where(np.isfinite(s), s, 0.0)


def avg_daily_range(P: dict, days: int = OB["adr_days"]) -> pd.Series:
    """Average high–low range of the last `days` completed sessions (fixed for the next day's board)."""
    return (P["H"] - P["L"]).iloc[-days:].mean()


def zone_levels(z: dict | None, side: str, last: float | None) -> dict | None:
    """Z / S1 / R1 / R:R and where price sits, for one zone. Bullish: Z = zone top, S1 = zone bottom,
    R1 = highest high since the break. Bearish mirror."""
    if not z or z.get("status") == "broken" or not last:
        return None
    if side == "bull":
        Z, S1, R1 = z["top"], z["bot"], z["ext"]
        where = "in zone" if S1 <= last <= Z else "above zone" if last > Z else "below zone"
        rr = (R1 - Z) / (Z - S1) if Z > S1 and R1 > Z else None
    else:
        Z, S1, R1 = z["bot"], z["top"], z["ext"]
        where = "in zone" if Z <= last <= S1 else "below zone" if last < Z else "above zone"
        rr = (Z - R1) / (S1 - Z) if S1 > Z and R1 < Z else None
    return {"z": Z, "s1": S1, "r1": R1, "rr": None if rr is None else round(rr, 1), "where": where,
            "status": z["status"], "born": z["born"]}


def board(rows: list[dict], top: int = 20, per_sector: int = 2) -> dict:
    """rows: dicts with symbol, name, industry, last, pchange, strength, zones (+ optional event).
    Returns the Bullish and Bearish boards, strongest first, at most `per_sector` per industry."""
    out = {}
    for side, sign in (("bullish", 1), ("bearish", -1)):
        cand = sorted([r for r in rows if r["strength"] * sign > 0], key=lambda r: -r["strength"] * sign)
        seen, pick = {}, []
        for r in cand:
            ind = r.get("industry") or ""
            if ind and seen.get(ind, 0) >= per_sector:
                continue
            seen[ind] = seen.get(ind, 0) + 1
            zs = "bull" if sign > 0 else "bear"
            lv = None if r.get("event") else zone_levels((r.get("zones") or {}).get(zs), zs, r.get("last"))
            pick.append({k: r.get(k) for k in ("symbol", "name", "industry", "last", "pchange", "event")}
                        | {"strength": round(float(r["strength"]), 2), "levels": lv})
            if len(pick) >= top:
                break
        out[side] = pick
    return out


def chart_pack(P: dict, f: dict, syms, bars: int = 80) -> dict:
    """Compact daily candles for the app's zone charts: {sym: {d0, o, h, l, c, sma50}} (dates shared)."""
    sub = lambda X: X.iloc[-bars:]
    dates = [d.date().isoformat() for d in P["C"].index[-bars:]]
    out = {}
    for s in syms:
        if s not in P["C"].columns:
            continue
        r = lambda X: [None if pd.isna(v) else round(float(v), 2) for v in sub(X)[s].values]
        out[s] = {"o": r(P["O"]), "h": r(P["H"]), "l": r(P["L"]), "c": r(P["C"]), "sma50": r(f["sma50"])}
    return {"dates": dates, "stocks": out}
