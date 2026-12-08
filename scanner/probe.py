import json
import market_intel as m
from nse import NSE
n = NSE(pause=0.2)
best = None
for v in ("NIFTY%20500", "NIFTY500", "500"):
    d = m.nse_json(n, "/api/NextApi/apiClient/marketWatchApi?functionName=getIndicesData&symbol=" + v, m.REF_INDEX)
    q, ad = m.parse_index_quotes(d)
    b = (d or {}).get("data") or {}
    first = (b.get("data") or [{}])[0] if isinstance(b, dict) else {}
    print("PROBE", v, len(q), ad, "first:", first.get("symbol"), "keys:", {k: x for k, x in b.items() if k != "data"} if isinstance(b, dict) else type(b))
    if len(q) >= 400 and best is None:
        best = q
        print("PROBE row", json.dumps((b["data"])[1])[:900])
if best is not None:
    off = set(m.nifty500_list(n))
    print("PROBE official list", len(off), "overlap", len(off & set(best.index)), "extra", sorted(set(best.index) - off)[:8], "missing", sorted(off - set(best.index))[:8])
    y = m.yahoo_quotes(sorted(best.index))
    j = best.join(y, rsuffix="_y", how="inner")
    diff = (j["last"] / j["last_y"] - 1).abs() * 100
    print("PROBE vs Yahoo n", len(j), "median diff %", round(diff.median(), 3), "p95", round(diff.quantile(.95), 3), "worst", diff.nlargest(5).round(2).to_dict())
    print("PROBE pchange diff median", round((j["pchange"] - j["pchange_y"]).abs().median(), 3), "value ratio median", round((j["value_cr"].astype(float) / j["value_cr_y"].astype(float)).median(), 3))
    print("PROBE nulls", best.isna().sum().to_dict())
