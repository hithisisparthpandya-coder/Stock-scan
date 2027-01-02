# Build backlog (daily improvement sessions)

Work top to bottom, one item (or one slice) per daily session. Tick it off here with the date when it's merged.
Everything is research or paper trading: no broker integration, no order placement, no change to live settings.

## Now
- [ ] **Data audit** (accuracy goal agreed 2026-12-26: data aimed at 100% correct), in slices, each with tests:
      1. [x] 2026-12-26 Nifty 50 closes: NSE's archived index file vs Yahoo ^NSEI for the last 60 sessions; holidays vs NSE's
         holiday list (`scanner/data_audit.py`, first real run with Monday's scan; Muhurat sessions noted, not flagged)
      2. [x] 2026-12-30 Corporate actions: every split/bonus adjustment the scan applies (`strategy.adjustment_factors`)
         vs NSE's corporate-action list, last 60 sessions (unlisted adjustment / missed split-bonus / ratio off by >2%;
         listed rights, demergers, dividends noted). First real run with the next scan.
      2b. [x] 2026-12-31 Stock closes: stored NSE closes vs Yahoo .NS closes for a rotating 50-stock sample (by date alone,
         whole universe every ~10 days), last 20 sessions, from each stock's last split/bonus on (Yahoo's Close is
         split-adjusted); >0.1% / 5-paise tick or a traded day missing from the store is a mismatch. First real run with
         the next scan; tolerance not yet verified against live Yahoo data (cloud session can't reach Yahoo).
      2c. [x] 2026-12-31 Data fix from the first corporate-action audit: 19 of 19 listed splits/bonuses (TECHM 1:1 bonus,
         BOSCHLTD 10→2 split, …) were never adjusted, because NSE's sec_bhavdata_full carries the raw previous close on
         ex-dates; fake −50…−95% days reached the strategies, charts and zones (m_reversal held TECHM as a "loser").
         Factors now come from NSE's list (`scanner/corp_actions.py`, `docs/data/corporate_actions.json`), scan and
         backtest. The backtest's whole history had the same gap (733 of 882 listed splits/bonuses since 2015 applied
         from the list in the re-run); its out-of-sample results changed (selector OOS CAGR 14.9% → 20.6%).
         Follow-up the same day: a factor is no longer rejected when the adjusted day stays inside NSE's 20% band
         (11 small bonuses, e.g. KARURVYSYA 1:10 on 2018-08-14, had been rejected); takes effect with the next backtest.
      2e. [x] 2027-01-01 Backtest history: a past year counted as complete once its file reached 24 Dec, so the run at
         00:00 IST on 1 Jan left 28–31 Dec 2026 out for good. A past year is now topped up to 31 Dec once (marker file).
      2f. [x] 2027-01-01 Data fix from the audit's one corporate-action mismatch: BOSCHLTD's 10→2 split and 3:1 bonus went
         ex together on 2026-12-23 as two rows of NSE's list; the scan applied only the bonus (×0.25, not ×0.05), so a
         fake −76% day (13,684 → 3,270) reached the charts and strategies, and the audit compared against the split row.
         Same-day rows are now multiplied (`corp_actions.combine_listed`) in the scan, backtest and audit. 34 such
         pairs since 2020 in the list (BAJFINANCE 2025-06-16, BAJAJFINSV 2022-09-13, 360ONE, CGCL, NAZARA…), wherever
         NSE's previous close was raw. Backtest re-run the same day: selector OOS (2021 on) CAGR 20.3% → 21.6%, max
         drawdown −30.1% → −24.7%, Sharpe 0.69 → 0.75 (Nifty 10.2%); biggest strategy moves IBS −14.8% → −5.6%, Turtle 55
         12.5% → 18.9%. Current selection unchanged.
      2d. [x] 2027-01-03 Stock-close audit: all 114 mismatches on 2027-01-01 (and the first run's 41) were "missing in
         NSE" days. Confirmed via cm-market: BGRENERGY, ZEEMEDIA, PKTEA, UYFINCORP trade in the BE (trade-for-trade)
         series, which the scan never stores; CYBERMEDIA is back in EQ (its 6 missing days fit a BE spell). The three
         NSE parsers now also record who traded only outside EQ each day (`data_cache/series.csv.gz`, 60 sessions,
         20-session backfill once on the next scan); the audit notes those days instead of flagging them. A day with
         no such record stays a mismatch. Not yet confirmed: MAHSCOOTER (9 days) and LAL (19) aren't in cm-market's
         list; the next audit will show whether NSE's file has them in BE/BZ or they are a real gap.
      2g. Follow-up from 2d: a stock that leaves EQ just stops in the store (its last close goes stale), and one that comes
         back (CYBERMEDIA) has a gap its next return spans as one day. None is held by a ledger or listed today; check
         whether strategies/ledgers should drop or flag a symbol whose last stored close is older than the last session.
      3. Global assets in INR and AMFI NAVs: spot checks against a second source
      Output `docs/data/data_audit.json` (each check, mismatches with both values) and a line in the scan log; never auto-"fix"
      a value by picking the source that looks better – a mismatch is a bug to trace to its root.
- [ ] **Decision journal**: log every pick, veto, selector choice and paper trade with what it predicted (entry, stop, target,
      regime, chosen strategies), score each after 1 week and 1 month, and set each strategy's live hit rate / average R /
      drawdown beside its backtest in `docs/data/journal.json`. Shown as measurement only; rules change only after a gap
      persists ≥ 3 months and the fix holds on unseen years.
- [x] 2026-12-08 **Selector paper ledger**, asset strategies: `scanner/selector_ledger.py` → `ledger_selector.json`
      (₹35,000, ⅓ per strategy), Library tab, Paper record, one Telegram line when the selection changes
- [x] 2026-12-10 **Selector paper ledger, monthly stock strategies**: tracked from library.json's month-end list
      (1/15 each, scan's split-adjusted closes). Remaining slice below.
- [x] 2026-12-12 **Selector paper ledger, rule stock strategies**: the slot runs the rule's own signals each evening
      (scan's history, textbook rules, 5 places, trade at the next close, 0.2%/trade); positions kept on a re-pick.
      Signals are computed only when the ledger needs a rule strategy. Swing funnels stay "untracked".
- [x] 2026-12-09 **Current holdings for stock strategies** in `library.json`: today's top-15 list for each monthly strategy and
      the open positions / today's entries for each rule strategy, so the Library tab can show exactly what to hold.
- [x] 2026-12-13 **Map asset holdings to real funds**: use the top fund of each bucket in `mf.json` (Nifty 50 index fund,
      gold FoF, liquid fund…) and name the S&P 500 / Nasdaq fund-of-funds, noting when overseas FoFs are closed
      to new money.
- [x] 2026-12-08 Fix the backtest schedule (now every Sunday; the old cron ORed day-of-month and day-of-week)

- [x] 2026-12-09 cm-market connector as the first live price + index source (`scanner/cm_market.py`); needs the
      `CM_MARKET_URL` repo secret
- [x] 2026-12-10 Live session every 2 minutes from cm-market only; live-data branch read by the app via GitHub's API
- [x] 2026-12-10 Windows app 1.5.0 reads live.json from the live-data branch too

## Strategies to add (textbook settings only, one or two per session)
- [x] 2026-12-14 Donchian 20/10 breakout (Turtle System 1) · MACD(12,26,9) signal-line crossover (Appel), as rule strategies
- [x] 2026-12-15 ADX(14) > 25 trend (Wilder: +DI over -DI in, -DI over +DI out) · Keltner channel breakout
      (Keltner's original ten-day rule: typical-price average ± average range), as rule strategies
- [x] 2026-12-17 IBS mean reversion (close in the bottom 20% of the day's range, above the 200-day; out above 80%,
      Pagonidis), as a rule strategy
- [x] 2026-12-18 Turn-of-month on Nifty (last 4 + first 3 trading days, Etula et al.) · Sell in May (Nov–Apr only,
      Bouman & Jacobsen), as asset strategies
- [x] 2026-12-19 Selector paper ledger: follows the turn-of-month rule day by day (its slot used to wait in cash, untracked)
- [x] 2026-12-20 NSE sector-index momentum rotation (top 3 of 10 sectors by 6-month return, via sector ETFs; Faber), tracked
      by the selector paper ledger like the other asset strategies
- [x] 2026-12-22 Nifty valuation timing: Franklin India Dynamic PE Ratio FoF's P/E band table on Nifty 50's month-end P/E
      from NSE's archived daily index files (point in time, 2012 on), as an asset strategy tracked by the selector ledger
- [x] 2026-12-23 Pairs trading in Nifty banks (Engle–Granger cointegration at 5%, 2σ entry, 0σ exit; Gatev et al. 12-month
      formation / 6-month trading), paper only, with its holdings in the Library tab
- [x] 2026-12-24 Selector paper ledger: follows the bank pairs strategy (own pairs from the last 252 sessions,
      2σ in / 0σ out at the next close, re-formed every 126 sessions, trades kept on a re-pick)
- [x] 2026-12-26 Gold / Nifty ratio switch: Kaeppel's SPX/gold rule (21-month EMA of the ratio, one-month wait) on Nifty
      in rupees, as an asset strategy tracked by the selector ledger
- [ ] Crypto: BTC weekly trend, BTC dominance switch
      Note 2026-12-25: no published rule with fixed settings found yet for a BTC *weekly* trend (Liu & Tsyvinski report
      weekly momentum as regressions and quintile sorts, not a trading rule; the 10-month BTC trend already exists), and
      BTC dominance needs total crypto market-cap history the data sources don't give. Needs a cited source first.
- [x] 2026-12-25 Post-results drift, slice 1: each evening's NSE event calendar is kept in `docs/data/results_history.json`
      (symbol → board-meeting date → first/last day seen, plus the days the calendar was read), point in time, never pruned
- [ ] Post-results drift – the strategy itself, once that history covers enough quarters (at least 4)

## Checks to add to the selector (shown as sensitivity, never used to choose settings)
- [x] 2026-12-10 Switching cost 1% · top 2 and top 5 slots · Indian capital-gains tax drag (20.8% STCG on each year's gain)
- [ ] Each strategy's live paper record alongside its backtest once 3 months of data exist

## Done
- [x] 2026-12-20 Data fix: the delayed 16:42 IST scan on 2026-12-15 ran before NSE published that day's index file, so its
      Nifty close was skipped silently and never retried (that scan used 12-14's close; the two Nifty 50-day averages
      then disagreed by ~65 points). Each run now re-asks for missing Nifty closes in the last 60 sessions and logs a warning.
- [x] 2026-12-16 Health fix: a Telegram network outage (api.telegram.org unreachable) crashed the 14:05 UTC scan, so that
  run's picks were never published. Alerts now retry twice and then give up quietly; the scan always finishes and publishes.
- [x] 2026-12-13 Data fix: NSE's archive served the previous session's file under holiday names, so 85 holidays since 2019
      (18 in the scan's 14-month window, e.g. 2026-11-24) were stored as zero-return sessions, and stocks that moved >2%
      the day before got a fake corporate-action adjustment. Parsers now check the file's own trade date and phantom days
      are dropped from both caches. Backtest re-run (baseline OOS PF 1.07 → 1.23; verdict still "no proven edge").
      Open item: the paper ledger re-based LGEINDIA on 2026-11-24 (entry 1,740 → 1,703.98) and was not re-simulated.
- [x] 2026-12-10 Fix: the live session's push to main hit a rebase conflict on live.json at 14:42 and stayed stuck
      mid-rebase, so main (Pages, Windows app) froze at 14:41 until the 16:05 snapshot; the app's live-data branch was
      unaffected. Pushes now rebuild on main's tip each try (the one-off live update too)
- [x] 2026-12-09 Reliability: Keeper workflow replaces GitHub's dropped cron for live updates (every 15 min) and the
      evening scan; "scan missing" Telegram alert; delayed-Yahoo labels in the Live tab and alerts; phone overflow fix
- [x] 2026-12-08 Data fix: NSE's Nifty 500 snapshot (old endpoint retired, 404) moved to its current API, with Yahoo for
      watched stocks outside it; evening sector moves now come from official closes (they had been silently missing)
- [x] 2026-12-08 Strategy library (28 strategies) + walk-forward selector + global assets in INR + Library tab
- [x] 2026-12-08 Order-block zones, strength boards, zone charts, research (d) + its paper ledger
