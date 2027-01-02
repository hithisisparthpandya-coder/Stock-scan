# ATM Stock Scan — daily NSE funnel + Telegram + iPhone & Windows apps

Branded for Absolute Tech Management LLP. Internal tool for personal use — a screen, not investment advice.

Every weekday at 7:30 pm IST, GitHub runs the scanner in the cloud:
NSE official bhavcopy → drops ASM/GSM surveillance stocks → liquidity → uptrend →
volume surge → breakout / pullback setup → stop fits your 1% risk budget → top 15 ranked.
Picks go to Telegram and to the web app on your iPhone. Free to run.

## One-time setup (about 15 minutes)

1. **Telegram bot**
   - In Telegram, open **@BotFather** → send `/newbot` → pick a name → copy the **token**.
   - Open your new bot and send it "hi".
   - In a browser open `https://api.telegram.org/bot<TOKEN>/getUpdates` and copy the number after `"chat":{"id":` — that is your **chat ID**.
2. **GitHub repo** — create a free account, then a new **public** repository (e.g. `stock-scan`) and upload everything in this folder (keep the folder structure, including `.github/`).
   *Free GitHub Pages needs a public repo. The repo shows only the daily picks — no personal data.*
3. **Secrets** — repo → Settings → Secrets and variables → Actions → New repository secret:
   - `TELEGRAM_BOT_TOKEN` = the token
   - `TELEGRAM_CHAT_ID` = the chat ID
4. **App hosting** — repo → Settings → Pages → Source: *Deploy from a branch* → `main` / `/docs` → Save.
5. **First run** — repo → Actions → *Daily stock scan* → Run workflow → tick **force** → Run.
   The first run downloads ~14 months of NSE history (≈10 min). After that each run takes ~1–2 min.
6. **iPhone / iPad** — open `https://<your-github-username>.github.io/stock-scan/` in **Safari** → Share → **Add to Home Screen**.

## Windows app
1. Run `ATM-Stock-Scan-Setup-1.5.0.exe`. It installs for your user only (no admin rights) with Start-menu and desktop shortcuts.
   The installer is not code-signed, so Windows SmartScreen may say "Windows protected your PC": click **More info → Run anyway**.
2. On first launch, paste your GitHub Pages address (step 6 above) and tick **Start with Windows** if you want it in the tray.
3. The app checks for a new scan every 30 minutes while it runs and shows a Windows notification when one lands.
   Closing the window keeps it in the system tray; right-click the tray icon to quit.
- Rebuild after changes: Actions → *Build Windows app* → Run workflow (downloads the .exe as an artifact),
  or locally on Linux with `cd desktop && npm ci && npm run dist` (needs `makensis`).
- `docs/index.html` is the single UI for both the iPhone and Windows apps; `desktop/sync-ui.js` copies it in.

## ⏱ Keeper and the 2-minute live session (from 2026-12-10)
GitHub's built-in scheduler is best-effort; for this repo it dropped ~90% of the live runs and started the evening scan
up to 11 hours late. **Keeper (reliable clock)** (`keeper.yml`, `scanner/keeper.py`) keeps time instead, Mon–Fri IST:
- **9:05 am: live session** (`live.yml` with `session`, `scanner/live_session.py`): one job that updates every
  **2 minutes** until 3:52 pm. Prices and indices come **only from the cm-market connector** (NSE live data, 1–3 min lag);
  NSE's website is used only for FII/DII flows and announcements, and news feeds, all refreshed every ~15 minutes.
  The keeper re-dispatches the session every 30 minutes: while one runs this only queues, and if one died it restarts it.
- **4:05 pm** closing snapshot · **7:35 pm** evening scan (backup 9:35 pm).
- Publishing: every cycle to the `live-data` branch (one replaceable commit, so no history piles up), which the
  web app reads through GitHub's API (fresh within seconds; 60 requests an hour per network, after which it falls back);
  every ~10 minutes to main, for GitHub Pages and the Windows app. Each push to main rebuilds the live.json commit on
  main's latest tip (the newest snapshot wins), so a clash with another job's commit can't stall it.
- Telegram: intraday alerts within one cycle (~2–4 min of the move); one warning if prices stop updating for ~6 minutes,
  and one when they're back. The Live tab turns red if its data is more than 8 minutes old in market hours.
- If NSE's file for a trading day still can't be downloaded after 9 pm IST, Telegram gets one "Scan missing" warning.
- To stop everything: Actions → Keeper → ⋯ → Disable workflow.

## ⚡ Live market tab (intraday)
Every 2 minutes from 9:15 am to 3:30 pm IST (Mon–Fri), **Live market update** (`.github/workflows/live.yml`) writes
`docs/data/live.json`; the app's **⚡ Live** tab re-checks it every minute while open. It shows:
- Nifty, India VIX, advances/declines, FII/DII flows and sector moves.
- **Top 10 gainers and losers** in the Nifty 500, each with a "why it moved" read: NSE announcements, results dates,
  news headlines (with sentiment), sector peers, volume pace, opening gap, 20-day high/low, 50-DMA, 52-week high/low, circuit.
- **Market Mood** (0–100) and the **sentiment-adjusted picks** (see below), refreshed with live prices and news.
- **Your watchlist**: today's picks, paper orders and paper positions with live P&L and distance to the stop.
- Telegram pings only for big moves: a watched stock ±3% on the day, or touching its stop or target (once per day each).

If GitHub starts a run only after the close (it often runs hours late), the job saves one closing snapshot of the
last session instead of skipping, with no Telegram pings.

Prices come only from the **cm-market connector** (NSE live data, 1–3 min lag; repo secret `CM_MARKET_URL`). Data more
than 20 minutes old is refused; if the connector is down the app keeps the last snapshot and says how old it is. Watched stocks outside
the Nifty 500 come from the connector too. This isn't a licensed real-time feed. It never places orders.

## Sentiment layer (paper test)
All formulas live in `scanner/sentiment.py`; the weights were fixed by hand, **not fitted to past prices** (there is no
free history of old headlines to test them on).
- Headline score h = tanh(Σ finance-phrase weights / 2), from −1 to +1 ("bags order" +2, "downgrade" −2, "SEBI order" −2 …).
- Stock news sentiment N = tanh(Σ h × 0.5^(age/24h) / 1.5), using headlines from the last 72 h that name the company
  (Google News, ET, Moneycontrol, Mint, Business Standard).
- Market Mood = weighted average of breadth 25%, advancers 20%, calm VIX 20%, Nifty trend 15%, news tone 20%, FII+DII flows 10%.
  Below 35 (fear): no new suggestions. 35–50: at most 2, at half risk. Mood can only lower risk.
- Sentiment-adjusted score = technical score + 15·N + 5·(sector move, capped ±1%). Red-flag or strongly negative news vetoes a pick.
  In the evening scan the sector move is the median of the scan day's official closes. Until 2026-12-08 it was missing
  (NSE had retired the endpoint it came from), so sentiment paper trades picked before then had no sector term.
- Each evening the scan writes `universe.json` (context for the live job) and the sentiment list, which
  `docs/data/ledger_sentiment.json` paper-trades with the same rules and capital as the main ledger. Compare the two in **Paper record**
  before letting sentiment change anything live.

## Mutual funds (long term)
The app has two modes: **📈 Stocks** (swing scanner, paper trading) and **🏦 Mutual funds** (long-term planner).
- Screens ~400 Direct-Growth funds across 15 categories from AMFI's full NAV history, refreshed on the 1st of
  each month (Actions → **Mutual fund review**, or run it now), with a Telegram summary.
- Index funds: same index → higher 3-year return wins (lower costs/tracking error); ties go to the longer record.
- Active funds (5+ years): consistency vs category median, return per unit of risk, smaller falls, 5-year CAGR –
  all on the same recent window so no fund skips a crash. An "active vs index" table shows how many beat the index.
- Planner: Conservative / Balanced / Aggressive, your lump sum (default ₹50,000) invested now or by STP over
  6–12 months from a liquid fund, plus a monthly SIP, split per fund in ₹100 steps; a 3-fund "Simple" version
  for small SIPs; outcome ranges from every historical start month (weak / typical / strong).
- Past returns don't guarantee future returns. A screen, not investment advice.

## 🧱 Zones tab (order blocks – test only)
Inspired by order-block.com, rebuilt on free NSE data and checked against 10 years of history before being trusted.
- **Bullish / Bearish strength boards** for the 200 most-traded stocks: today's move from the open ÷ the stock's average
  daily range (50 sessions), counted only when the move is one-sided; max 2 per industry. Live during market hours
  (from the ~15-minute NSE snapshot), last close otherwise. Stocks with results within 7 days are flagged and get no levels.
- **Zone chart** for any board stock, pick or paper position (tap it): daily candles, bullish/bearish order-block boxes,
  Z (zone edge), S1 (stop beyond the far edge), R1 (high/low since the break), R:R and a position size from your
  capital and 1% risk. Pick cards open the same chart.
- **First retests today**: stocks that came back into a fresh bullish zone, sized like a pick.
- Paper test of (d) approved 2026-12-08: each scan paper-trades these retests in `docs/data/ledger_orderblock.json`
  (same capital, 1% risk, max 3 positions and exits as the main ledger; stocks with results due are skipped), shown in
  **Paper record** and the Zones tab. The live picks are unchanged.
- The order-block result (research d) and every other research idea now show in the **Strategy lab**.
- Rules live in `scanner/orderblock.py`; written down from the site before testing, not tuned. Daily, not 5-minute,
  because intraday history isn't free. Live picks stay on the baseline funnel.

**Research e (test only):** would the baseline funnel do better with up to 5 positions instead of 3, or by
swapping a stale holding (held ≥5 days, never reached +0.5R) for a new signal when all slots are full? Rules fixed
before the test; shown in the Strategy lab; the live 3-position rule is unchanged.

## 🧠 Library tab (strategy library + selector – research and paper only)
38 published strategies, each with its textbook settings (nothing tuned), turned into monthly equity curves in rupees:
- **Indian stocks – swing:** the app's funnels (baseline, adaptive, breakouts only, order blocks).
- **Indian stocks – rules:** Turtle 55/20 breakout, Donchian 20/10 breakout, golden cross, Appel MACD(12,26,9) crossover, Wilder ADX(14) > 25 trend, Keltner 10-day channel breakout, Pagonidis IBS mean reversion (IBS < 0.2 above the 200-day, out at IBS > 0.8), Connors RSI-2, Bollinger reversion, Crabel NR7 breakout.
- **Indian stocks – pairs (from 2026-12-23):** pairs trading in the 14 Nifty Bank stocks (Gatev, Goetzmann &
  Rouwenhorst, 2006). Every 6 months, the last 12 months of log closes are tested pair by pair with the Engle–Granger
  cointegration test at 5% (critical value −3.34); the 5 strongest pairs with a positive hedge ratio are watched for the
  next 6 months. When a pair's spread is more than 2σ from its mean at the close, the rich bank is sold and the cheap one
  bought at the next open (β-weighted, one fifth of equity per pair); it closes when the spread crosses back through its
  mean, or at the end of the 6 months. The app's costs on every leg. Paper only: an overnight short in India needs stock
  futures or stock lending, whose fees and margin aren't charged; today's 14 banks are used for every year (hindsight).
  From 2026-12-24 the selector paper ledger follows it too (see below).
- **Indian stocks – monthly:** vol-adjusted momentum (with and without a market filter), 12-1 momentum, low volatility,
  52-week high, 1-month reversal – top 15 of the 200 most-traded stocks.
- **Global assets (INR, Yahoo data):** buy-and-hold Nifty / S&P 500 / Nasdaq 100 / gold, 60/40, all-weather
  (inverse volatility), Faber 10-month trend, Antonacci dual momentum, top-2 rotation,
  Sell in May (Nifty November–April, else a liquid fund; Bouman & Jacobsen), turn of the month (Nifty on the last 4 and
  first 3 trading days, else a liquid fund; Etula et al., *Dash for Cash*). Turn of the month runs on daily closes and pays
  the same 0.2% of turnover as the others, on two full switches a month (about 9–10% a year).
  Valuation timing (from 2026-12-22): each month end, Nifty 50's P/E sets the Nifty share by the band table of Franklin
  India Dynamic PE Ratio FoF (P/E ≤ 12 → 95%, 12–16 → 80%, 16–20 → 60%, 20–24 → 40%, 24–28 → 20%, above 28 → 5%: the
  middle of each published range), the rest in a liquid fund. The P/E is the one NSE printed that day in its archived
  daily index file (`scanner/valuation.py`), so it is point in time; the archive starts in 2012, so this curve does too.
  NSE switched the P/E to consolidated earnings in 2021 and the series is used as published, break included.
  Nifty / gold switch (from 2026-12-26): Jay Kaeppel's SPX/gold ratio rule (Investing.com, Oct 2018) applied to Nifty
  in rupees – all in Nifty while the Nifty-to-gold ratio of month-end closes is above its 21-month exponential average,
  otherwise all in gold, acted on one month late ("wait one month"), exactly as published. No published Nifty-specific
  rule with fixed settings was found; Kaeppel's settings were fitted in-sample on US data, so Indian years are unseen by it.
- **Indian sectors (ETFs):** sector rotation – each month end, hold the 3 strongest of 10 Nifty sector indices (Auto, Bank,
  Energy, FMCG, Infrastructure, IT, Metal, Pharma, PSU Bank, Realty) by 6-month return, a third each (Faber, *Relative
  Strength Strategies for Investing*; no trend filter, so it stays invested in a falling market). The ten are every
  long-running NSE sector index an ETF tracks, fixed before testing; Financial Services (mostly the same banks) and Media
  (no fund) are left out. Index prices from Yahoo: no dividends, ETF fees or tracking error. Many of these ETFs are newer
  than the index, so the early years could not have been traded this way.
- **Mutual funds:** Nifty / S&P 500 FoF / gold FoF rotation, else a liquid fund. **Crypto:** BTC buy-and-hold, BTC trend, BTC/ETH momentum.

The **walk-forward selector** picks, at each month end and using only earlier months, the 3 strategies with the best
36-month Sharpe that beat a 6% liquid fund (max one crypto; empty slots in cash; 0.5% cost per switch). Its record on
years it never saw is compared with Nifty, and a deflated Sharpe ratio shows how likely the best strategy's edge is real
after trying this many. Checks shown beside it (never used to pick its rules): other lookbacks, a 1% switching cost,
best 2 or 5 instead of 3, and an after-tax line (20.8% short-term gains tax on each year's gain). Built by `scanner/library.py` and `global_assets.py` during **Strategy backtest** → `docs/data/library.json`.
**What the stock strategies hold** (`current_holdings` in `library.json`): each rule strategy's open paper positions
(entry date, entry price, return) plus the buys/sells its last close triggers for the next open; each monthly
strategy's list from the last month end, sized for a fresh ₹35,000 account (15 slots), with a preview of what
today's close would change. Shown in the Library tab, including under a chosen stock strategy.
**Which fund to hold** (`asset_funds` in `library.json`): under every asset allocation the Library tab names a real
fund – Nifty 50, gold and cash map to the top fund of their bucket in `mf.json` (the Mutual funds tab's ranking);
S&P 500 and Nasdaq 100 name Motilal Oswal / ICICI Prudential fund-of-funds with a warning that overseas FoFs pause
new money at times under SEBI's industry limit; US bonds and crypto carry their route and tax notes;
each sector names one ETF with a thin-trading warning.
The **selector paper account** now tracks monthly stock strategies too (their month-end list, 1/15 of the slot
each, priced from the scan's split-adjusted closes) and, from 2026-12-12, rule-based stock strategies: the slot runs
the rule itself like a fresh account (5 places of a fifth each, starting in the liquid fund), using the scan's own
textbook entry/exit signals; a close's signal trades at the next close (the backtest uses the next open), 0.2% per
trade, and a re-pick of the same strategy keeps its positions. From 2026-12-19 the turn-of-month rule is followed day
by day: at each close its slot moves to Nifty if the next session is in the window, else to the liquid fund, paying
0.2% of turnover per switch (around an exchange holiday it can be a day late).
From 2026-12-24 the bank pairs strategy is followed too: its slot forms its own pairs from the last 252 sessions of the
scan's closes when it is taken up (the library's Engle–Granger test at 5%), opens a pair beyond 2σ (short the rich bank,
long the cheap one, a fifth of the slot beta-weighted across the legs), closes it when the spread is back through 0σ,
and closes everything and re-forms after 126 sessions. Orders trade at the next close, 0.2% on each leg; the short leg
is paper only. A re-pick keeps its trades. Only the app's swing funnels still wait in cash.
No orders are ever placed; real money stays behind the paper-trading gate.

**Selector paper ledger** (`docs/data/ledger_selector.json`, from 2026-12-08): each scan marks the selector's finished
month-end choice to market, ₹35,000 split three ways, next to Nifty. The mid-month choice is provisional and ignored.
A new choice trades at the first close after the scan that sees it; only finished daily bars count, so it runs about a
day behind. Telegram gets one line when the selection changes. Monthly and rule-based stock strategies are tracked
(above); if one of the app's swing funnels is chosen, its slot waits in the liquid fund and is flagged.

## Strategy lab (backtest)
1. Actions → **Strategy backtest** → Run workflow. The first run downloads NSE bhavcopies from 2015 (1.5–3 h);
   it then refreshes itself every Sunday and on the 1st of each month in a few minutes.
2. Open the app → **Strategy lab**. It compares the current funnel with regime-adaptive momentum on
   design years (2015–2020) and unseen years (2021→), shows yearly returns vs Nifty, a robustness check,
   and a verdict: use adaptive / keep baseline / no proven edge.
3. To switch the live scanner, set `"live_strategy": "adaptive"` in `scanner/config.json`
   (only if the verdict recommends it). The app shows today's market regime either way.

### Research queue (test-only — never switched live without your approval)
One idea a week is added to the backtest report: the latest under `research`, all of them under `research_all` in `docs/data/backtest.json`.
- [x] (a) Monthly-rebalanced top-15 volatility-adjusted momentum portfolio (Nifty200 Momentum 30 style) vs Nifty buy-and-hold — added 2026-11-12
- [x] (a2) Same portfolio with a market filter: at each month end, if Nifty is below its 200-day average, sell all and hold a liquid fund (assumed 6%/yr; idle-cash run shown too) — added 2026-11-15
- [x] (b) Breakouts only, no pullbacks (baseline and adaptive funnels, all other settings unchanged) — added 2026-11-22
- Paper test of (b) approved 2026-11-22: each scan also runs the adaptive funnel with breakouts only and paper-trades it in `docs/data/ledger_breakout.json` (shown in **Paper record**). The live picks are unchanged.
- [x] (c) Wider trailing exit: once +1R, exit on a close below the 50-day average instead of the prior 20-day low (baseline and adaptive funnels, all else unchanged) — added 2026-11-29
- [x] (d) Order-block first retest on daily candles – the method order-block.com sells (zone = last opposite candle before a fast break of a swing high/low; buy the first return into the zone, stop below it), plus a "do zones hold?" study of every retest — added 2026-12-08 at your request
- Queue empty: new ideas need your go-ahead.

## Your settings
Edit `scanner/config.json`: `capital` (update as your account grows), `risk_pct` (0.01 = 1%),
`max_position_pct`, `min_turnover_cr`, `vol_mult`, `max_stop_pct`, `top_n`.

## Files
- `scanner/nse.py` — official NSE/SEBI data (bhavcopy, Nifty close, ASM/GSM lists, circular RSS)
- `scanner/funnel.py` — the live baseline funnel, results-date and fundamentals stages
- `scanner/strategy.py` — features, market regime, baseline + adaptive signals (shared by live and backtest)
- `scanner/backtest.py`, `bt_report.py`, `bt_data.py` — portfolio backtester, report, 10-year data cache
- `scanner/notify.py` — Telegram message
- `scanner/live.py`, `market_intel.py`, `sentiment.py` — intraday live job, movers analysis, news and the sentiment equations (`test_sentiment.py` tests them)
- `scanner/run.py` — daily entry point (`--demo` runs on synthetic data with no network)
- `scanner/test_funnel.py` — tests; the workflow runs them before every scan
- `scanner/orderblock.py` — order-block zones, strength boards and zone-chart data (research d; tests in `test_backtest.py`)
- `scanner/library.py`, `global_assets.py` — strategy library, walk-forward selector, global asset prices in INR
- `scanner/selector_ledger.py` — the selector's forward paper test (tests in `test_backtest.py`)
- `scanner/results_history.py` — keeps every results date NSE's event calendar shows (first/last day seen) in `docs/data/results_history.json`, for a future post-results drift test
- `scanner/data_audit.py` — data audit: each scan cross-checks the last 60 sessions' Nifty 50 closes (NSE's index file vs Yahoo ^NSEI, 0.01% tolerance) the stored sessions vs NSE's holiday list, and every split/bonus adjustment the scan applies vs NSE's corporate-action list (an unlisted adjustment, a missed split/bonus or a different ratio is a mismatch; a listed rights issue, demerger or dividend is noted only), and stored closes for a rotating sample of 50 stocks vs Yahoo's .NS closes over the last 20 sessions (0.1% or a 5-paise tick; compared from each stock's last split/bonus on, since Yahoo's Close is split-adjusted; the whole universe every ~10 days), writes every mismatch with both values to `docs/data/data_audit.json` and one line in the scan log; it never corrects a value itself. The scan stores NSE's EQ series only, so each day's file also records who traded only in another series (BE/BZ trade-for-trade, SME…) in `data_cache/series.csv.gz` (60 sessions); a day Yahoo has and the store lacks is noted, not flagged, when that record shows the stock in another series, and stays a mismatch otherwise
- `scanner/corp_actions.py` — splits and bonuses: NSE's daily file carries a raw previous close on an ex-date (found by the data audit on 2026-12-31: all 19 listed splits/bonuses in 60 sessions had gone unadjusted, e.g. TECHM's 1:1 bonus read as a −51% day), so the scan and the backtest take the factor from NSE's corporate-action list, kept point in time in `docs/data/corporate_actions.json` for the whole price-history window (monthly chunks, one-time backfill, recent window each run). A listed factor is applied in memory only (the stored history stays as NSE published it), only where NSE's previous close is unadjusted and the ratio explains that day's price move; one the prices reject is left out and the audit reports it as a missed action. A split and a bonus that go ex on the same day (listed as two rows, e.g. BOSCHLTD 2026-12-23: ×0.2 × 0.25) are multiplied into one factor.
- `scanner/mf.py`, `mf_classify.py` — mutual fund screening, model portfolios, SIP/lump-sum ranges
- `docs/` — the iPhone web app (reads `docs/data/picks.json`), ATM logo and fonts
- `desktop/` — the Windows app (Electron): tray, notifications, installer script

## Limits (read these)
- End-of-day only, by design. Entry = that day's close; buy next morning with a limit order.
- Fundamentals (ROE > 15%, D/E < 1 except banks/NBFCs, profitable, market cap > ₹500 cr) come from Yahoo Finance
  via yfinance, only for stocks that pass the price/volume funnel, cached 7 days. Missing data is flagged ⚠, never passed.
- Results dates come from NSE's event calendar (Yahoo as fallback); stocks with results in the next 7 days are dropped.
- Low-priced stocks (₹10–50) are allowed if they have 2× the normal liquidity, aren't in a 2%/5% circuit band,
  and pass fundamentals (market cap > ₹500 cr). Below ₹10 is excluded.
- If NSE's surveillance lists can't be fetched, the app shows a warning; check picks on nseindia.com.
- This is a screen, not investment advice. The decision and the risk are yours.
