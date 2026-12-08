# Build backlog (daily improvement sessions)

Work top to bottom, one item (or one slice) per daily session. Tick it off here with the date when it's merged.
Everything is research or paper trading: no broker integration, no order placement, no change to live settings.

## Now
- [ ] **Selector paper ledger.** Each evening, mark the selector's current holdings to market in
      `docs/data/ledger_selector.json` (₹35,000 start, ⅓ per chosen strategy): asset strategies from the INR asset
      prices, monthly stock strategies from their top-15 lists, rule strategies from their open positions. Show it in
      the Library tab and Paper record; one Telegram line when the selection changes at a month end.
- [ ] **Current holdings for stock strategies** in `library.json`: today's top-15 list for each monthly strategy and
      the open positions / today's entries for each rule strategy, so the Library tab can show exactly what to hold.
- [ ] **Map asset holdings to real funds**: use the top fund of each bucket in `mf.json` (Nifty 50 index fund,
      gold FoF, liquid fund…) and name the S&P 500 / Nasdaq fund-of-funds, noting when overseas FoFs are closed
      to new money.
- [ ] Fix the backtest schedule: cron `30 4 1-7 * 0` runs on days 1–7 OR every Sunday (cron ORs the two fields).

## Strategies to add (textbook settings only, one or two per session)
- [ ] Donchian 20/10 breakout · MACD(12,26,9) trend · ADX(14) > 25 trend · Keltner channel breakout
- [ ] IBS mean reversion (close in the bottom 20% of the day's range, above the 200-day)
- [ ] Turn-of-month on Nifty (last 4 + first 3 trading days) · Sell in May (Nov–Apr only)
- [ ] NSE sector-index momentum rotation (top 3 sectors by 6-month return, via sector index funds/ETFs)
- [ ] Nifty valuation timing (NSE P/E or dividend yield bands) – only if a free point-in-time history exists
- [ ] Pairs trading in Nifty banks (cointegration, 2σ entry, 0σ exit), paper only
- [ ] Gold / Nifty ratio switch · Crypto: BTC weekly trend, BTC dominance switch
- [ ] Post-results drift – only once a results-date history is collected

## Checks to add to the selector (shown as sensitivity, never used to choose settings)
- [ ] Switching cost 1% · top 2 and top 5 slots · Indian capital-gains tax drag
- [ ] Each strategy's live paper record alongside its backtest once 3 months of data exist

## Done
- [x] 2026-12-08 Data fix: NSE's Nifty 500 snapshot (old endpoint retired, 404) moved to its current API, with Yahoo for
      watched stocks outside it; evening sector moves now come from official closes (they had been silently missing)
- [x] 2026-12-08 Strategy library (28 strategies) + walk-forward selector + global assets in INR + Library tab
- [x] 2026-12-08 Order-block zones, strength boards, zone charts, research (d) + its paper ledger
