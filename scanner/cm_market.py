"""cm-market: live NSE cash-market data from Paarth's MCP connector (all equity prices refreshed every minute,
indices incl. India VIX and sectors). First price source for the live job, ahead of NSE's website, which often refuses
GitHub's servers (HTTP 403) in market hours, and Yahoo (~15 min delayed).

Speaks MCP's streamable-HTTP transport directly (JSON-RPC: initialize, then tools/call). Set the connector's address as
the repo secret CM_MARKET_URL; without it the live job keeps its old sources. Data older than 20 minutes is refused,
so a stalled crawler can't pass yesterday's prices off as live.
"""
from __future__ import annotations

import datetime as dt
import json
import os

import pandas as pd

MAX_AGE = dt.timedelta(minutes=20)
MIN_COVER = 0.8                       # share of the wanted stocks it must return


class Client:
    def __init__(self, url: str, post=None, timeout: int = 30):
        if post is None:
            import requests
            post = requests.post
        self.url, self.post, self.timeout = url, post, timeout
        self.session, self._id = None, 0

    def _send(self, method: str, params: dict | None = None, notify: bool = False):
        body = {"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})}
        if not notify:
            self._id += 1
            body["id"] = self._id
        hdr = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.session:
            hdr["Mcp-Session-Id"] = self.session
        r = self.post(self.url, headers=hdr, json=body, timeout=self.timeout)
        sid = {k.lower(): v for k, v in (r.headers or {}).items()}.get("mcp-session-id")
        self.session = self.session or sid
        if notify:
            return None
        if r.status_code != 200:
            raise RuntimeError(f"cm-market {method}: HTTP {r.status_code}")
        text = r.text
        if "text/event-stream" in {k.lower(): v for k, v in (r.headers or {}).items()}.get("content-type", ""):
            msgs = [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:") and line[5:].strip()]
            msg = next(m for m in msgs if m.get("id") == body["id"])
        else:
            msg = json.loads(text)
        if "error" in msg:
            raise RuntimeError(f"cm-market {method}: {msg['error']}")
        return msg["result"]

    def call(self, tool: str, args: dict) -> dict:
        if self.session is None and self._id == 0:
            self._send("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                      "clientInfo": {"name": "atm-stock-scan", "version": "1"}})
            self._send("notifications/initialized", notify=True)
        res = self._send("tools/call", {"name": tool, "arguments": args})
        if res.get("isError"):
            raise RuntimeError(f"cm-market {tool}: {res.get('content')}")
        return json.loads(res["content"][0]["text"])


def from_env(env=None) -> Client | None:
    url = ((env if env is not None else os.environ).get("CM_MARKET_URL") or "").strip()
    return Client(url) if url else None


def _fresh(doc: dict, now: dt.datetime) -> bool:
    try:
        t = pd.Timestamp(doc["updatedAt"])          # e.g. 2026-12-09T17:55:26.744899200Z (nanoseconds)
    except (KeyError, ValueError, TypeError):
        return False
    return pd.Timestamp(now) - t <= pd.Timedelta(MAX_AGE)


def quotes(client: Client, symbols: set[str], now: dt.datetime) -> tuple[pd.DataFrame, dict]:
    """Quotes for `symbols` in the NSE snapshot's shape, or an empty frame if stale, thin or unreachable."""
    rows = []
    try:
        for prefix in sorted({s[0] for s in symbols}):
            doc = client.call("cm_get_equity_stocks", {"limit": 500, "symbolFilter": prefix})
            if not _fresh(doc, now):
                print(f"cm-market prices are stale (updated {doc.get('updatedAt')}); not using them.")
                return pd.DataFrame(), {}
            for d in doc.get("stocks") or []:
                if d.get("symbol") in symbols and d.get("lastTradedPrice"):
                    rows.append({"symbol": d["symbol"], "name": "", "industry": "", "open": d.get("openPrice"),
                                 "high": d.get("highPrice"), "low": d.get("lowPrice"), "last": d["lastTradedPrice"],
                                 "prev_close": d.get("preClosePrice"), "pchange": d.get("perChange"),
                                 "volume": d.get("volume"), "value_cr": d.get("value"),
                                 "year_high": d.get("fiftyTwoWeekHigh"), "year_low": d.get("fiftyTwoWeekLow"),
                                 "chg30d": d.get("perChange30d"), "ts": d.get("latestTimestamp")})
    except Exception as e:
        print(f"cm-market unavailable: {type(e).__name__}: {e}")
        return pd.DataFrame(), {}
    df = pd.DataFrame(rows).drop_duplicates("symbol").set_index("symbol") if rows else pd.DataFrame()
    if len(df) < MIN_COVER * len(symbols):
        print(f"cm-market returned {len(df)} of {len(symbols)} stocks; not using it.")
        return pd.DataFrame(), {}
    stamps = pd.to_datetime([r.get("ts") for r in rows if r.get("ts")], errors="coerce").dropna()
    df = df.drop(columns="ts", errors="ignore")
    df.attrs["session_date"] = stamps.max().date() if len(stamps) else None
    ch = df["pchange"]
    return df, {"advances": int((ch > 0).sum()), "declines": int((ch < 0).sum()), "unchanged": int((ch == 0).sum())}


def indices(client: Client, now: dt.datetime) -> dict:
    """{index name: {last, pchange, prev_close, advances, declines}} like parse_all_indices; {} if stale or unreachable."""
    try:
        doc = client.call("cm_get_live_indices", {"group": "", "nameFilter": ""})
    except Exception as e:
        print(f"cm-market indices unavailable: {type(e).__name__}")
        return {}
    if not _fresh(doc, now):
        return {}
    return {d["indexName"]: {"last": d.get("last"), "pchange": d.get("percChange"), "prev_close": d.get("previousClose"),
                             "advances": None, "declines": None}
            for grp in (doc.get("indices") or {}).values() for d in grp if d.get("indexName")}
