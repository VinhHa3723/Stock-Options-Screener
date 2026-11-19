# Stock Screener — RSI / Bollinger Bands / Moving Averages

Scans the S&P 500 and/or Nasdaq-100 every time you run it and flags stocks
that look **overbought** (candidates to short) or **oversold** (candidates
to go long) — the same read you'd get from manually checking RSI, moving
averages, and Bollinger Bands on each chart, just automated across ~550
tickers in one shot.

_**---More updates on the way---**_

## What it checks

For each stock, using daily price data:

- **RSI(14)** — is it above 70 (overbought) or below 30 (oversold)?
- **Bollinger Bands (20-day, 2σ)** — is price touching or beyond the upper
  band (overbought) or the lower band (oversold)? This is measured with
  **%B**, where `%B ≥ 1.0` means at/above the upper band and `%B ≤ 0.0`
  means at/below the lower band — a precise stand-in for "touching the top
  line" or "touching the bottom line."
- **Moving averages (20/50/200-day)** — used for trend context: is the
  stock in an uptrend or downtrend, and how far is it stretched from its
  50-day average?

Each stock gets a signal:

| Signal | Meaning |
|---|---|
| `STRONG_SHORT` | RSI overbought **and** price at/above the upper Bollinger Band |
| `WATCH_SHORT` | Only one of those two conditions is triggered |
| `STRONG_LONG` | RSI oversold **and** price at/below the lower Bollinger Band |
| `WATCH_LONG` | Only one of those two conditions is triggered |
| `NEUTRAL` | Neither condition is close |

On top of that, every row gets three more reads, which together make up a
**confluence score (0-4)**, one point per criterion that lines up in the
trade's direction:

1. **RSI** at the extreme (>= 70 for a short, <= 30 for a long)
2. **Bollinger Band**: price at/through the band on that side
3. **Volume**: the volume bar beats its 20-period SMA *in the trade's direction*
   (`Selling` on a down candle for a short, `Buying` on an up candle for a
   long; direction is read from close vs open, like the colors on the standard
   Volume indicator)
4. **Volume Profile**: today's close sits within 1% of the **POC** (point of
   control, the highest-volume price) or an **HVN** (high volume node)

The score is a count of how many of your criteria agree. It is **not** a
measured win rate. Rows are sorted highest score first.

The volume profile is **approximated from daily bars** (each day's volume is
spread across its high-low range) over the prior 90 trading days in 24 price
rows, and it **excludes today**, so today's own volume can't create the node
it's being tested against. A true profile is built from intraday trades, so
treat nodes as zones, and compare against your own chart's profile settings,
since a different lookback can shift the POC. Match `--vp-lookback` to the
range you use on TradingView.

There's also a separate **Trigger** column (`SHORT_TRIGGER` / `LONG_TRIGGER` /
`REENTRY_LOW_VOLUME` / `NONE`): price closed back *inside* a band it had closed
outside of the day before, on volume at/above its SMA. It's independent of the
score (re-entering the band pulls %B back inside, so a triggered row can score
lower on the band point that day). Triggered rows are pulled into the dashboard
and highlighted.

ADX was removed from the output. The functions are still in `indicators.py`
(`adx`, `adx_regime`, `adx_confidence`) if you ever want it back.

Penny stocks (price below a threshold, $5 by default) are excluded
automatically.

## The summary cards

The six cards at the top of the dashboard are clickable. Click one to list
every stock in that category in a panel below the cards, whatever its score,
with a **Side** column since a category can mix shorts and longs. Click the
same card again, or **Close**, to hide it. The Short and Long tables still only
show candidates scoring `--min-score` or higher.

| Card | Stocks listed |
|---|---|
| Full-confluence setups | Short or long side with a score of 4 |
| Confirmed re-entry triggers | `SHORT_TRIGGER` or `LONG_TRIGGER` |
| Strong short / Strong long signals | `STRONG_SHORT` / `STRONG_LONG` |
| On watch | `WATCH_SHORT` or `WATCH_LONG` |
| Total tickers | Every ticker with usable data |

## The Earnings column

Every ticker listed in the dashboard also gets an **Earnings** column, so you
can see whether a setup sits right next to a report. It's information only: it
doesn't change the score, the sort order, or any other column. Sorting by it
orders rows by days until the next report, and hovering a cell shows a summary.

Click **View earnings details** under a cell to open a panel below that stock:
the last report (date, before open/after close, EPS estimate vs reported,
surprise and result), the next report (date, timing, days until, EPS estimate),
revenue, and a table of the last 4 reported quarters. Several panels can be
open at once, and they stay with their stock when you sort or filter.

Results are colour-coded and marked with a symbol, so they don't rely on colour
alone: green `▲ Beat`, red `▼ Miss`, grey `● In line`, and muted text for
`No estimate`.

| Status | Meaning | Shown as |
|---|---|---|
| `JUST_REPORTED` | Last report was within `--earnings-recent-days` | `Reported Oct 30 (4d ago) · EPS 1.23 vs 1.10 · ▲ Beat +11.8%` |
| `UPCOMING` | Next report is within `--earnings-soon-days` | `Earnings Nov 12, after close (in 9d)` |
| `JUST_REPORTED+UPCOMING` | Both of the above | Both, on two lines |
| `NONE` | Neither | `Next Jan 28 (86d)` |

A surprise beyond 1% either way is a Beat or a Miss, and anything closer is In
line. Day counts are calendar days in New York time. `—` means Yahoo had no
earnings data for that ticker. A date range like `Nov 12-17 est.` means Yahoo
only has an estimated window, not a confirmed date.

**Where the data comes from:** everything is from Yahoo Finance, fetched per
ticker for the dashboard's candidates only (`--no-earnings` skips it).

- **EPS** comes from Yahoo's earnings calendar. **Beat and Miss compare EPS
  only**, because Yahoo has no revenue estimates for past quarters.
- **Revenue** is the reported figure, shown in the tooltip and the CSV, in the
  company's reporting currency (not always USD, e.g. ASML reports in EUR). It
  comes from the quarterly income statement, which can lag a report by weeks.
  When it does, the newer figure comes from Yahoo's earnings chart if that
  chart lines up with the statement. If not, you get the older quarter, and
  `last_revenue_current` is `False` so it can't be mistaken for the quarter
  just reported.

The CSV gets these columns, blank for tickers outside the dashboard:
`earnings_status`, `last_earnings_date`, `last_eps_estimate`, `last_eps_actual`,
`last_surprise_pct`, `last_result`, `days_since_last`, `next_earnings_date`,
`next_earnings_timing`, `next_eps_estimate`, `days_until_next`, `last_revenue`,
`revenue_currency`, `last_revenue_period_end`, `last_revenue_yoy_pct`,
`last_revenue_current`, `next_revenue_estimate`.

## The Whales Scan

After the scan, the dashboard's candidates (plus any `--flow-tickers`) get a
**Whales Scan** column: single trades worth at least `--block-min-dollars`
($1,000,000 by default) in the most recent regular session, 9:30-16:00 ET.
For example `4 prints · $12.3M · ▲ mostly buy (est.)`. Click **View whales
scan** for the 5 largest prints (time, price, shares, value, likely side,
exchange) and the opening/closing auction prints. Any `--flow-tickers` also
get their own watchlist table, even if they weren't in the scan. Like the
Earnings column, it's information only.

### Setup: Alpaca keys

The trades come from Alpaca's market data API, which is free:

1. Make a free account at [alpaca.markets](https://alpaca.markets) and
   generate an API key (Key ID and Secret Key).
2. Create a file called `.env` in the project folder with:
   ```
   ALPACA_API_KEY_ID=your-key-id
   ALPACA_API_SECRET_KEY=your-secret-key
   ```
   `.env` is in `.gitignore`, so the keys never get committed. Nothing in the
   screener prints or saves them.
3. Optional: `python probe_alpaca.py` checks what your plan allows (SIP and
   IEX coverage for AAPL's last session).

Alpaca's free plan includes the full consolidated tape (SIP) as long as the
data is at least 15 minutes old, so a run during market hours stops 16
minutes before now.

### How prints are read

- **Auctions:** opening/closing auction crosses (condition codes `O`, `5`,
  `6`) are listed separately and not counted, since they're scheduled crosses
  rather than someone's trade. The official open/close (`Q`, `M`) repeat the
  same cross and are dropped so it isn't counted twice.
- **Left out:** prints that don't reflect a live trade at that price and time:
  average price (`W`, and `B` on tapes A/B), derivatively priced (`4`),
  qualified contingent and contingent (`7`, `V`), late or out-of-sequence
  (`Z`, `U`, `L`, `G`), prior reference price (`P`), stopped stock (`1`),
  special settlement (`C`, `N`, `R`), corrected close (`9`), extended hours
  (`T`), and any print Alpaca marks canceled, incorrect or corrected.
- **Likely side is an estimate** (the tick rule): a trade above the last
  different price counts as a likely buy, below it a likely sell. "Mostly"
  needs 60% of the dollars.
- Large funds often split orders into many small pieces, so this won't catch
  everything.

**Without keys** (or if Alpaca refuses SIP data), it falls back to Yahoo's
1-minute bars and flags minutes with volume at least `--spike-mult` (10) times
the session's median minute, e.g. `2 spikes · ~$8.1M · ▲ up`. Those are volume
spikes, not individual trades, and the first 5 and last 10 minutes are marked
open/close. Treat them with care: Yahoo's minute volumes are often wrong (on
2026-11-17 it put 20.7M AAPL shares in one minute where the consolidated tape
had 44K), so a minute holding more than 10% of the day's volume is dropped as
bad data.

The CSV gets `big_prints_count`, `big_prints_dollars`, `big_prints_buy_dollars`,
`big_prints_sell_dollars` and `big_prints_source` (for the fallback, buy/sell
hold the up/down minutes' dollars).

## Quick start

```bash
pip install -r requirements.txt
python main.py
```

That's it — it'll pull the current S&P 500 + Nasdaq-100 ticker lists,
download ~2 years of daily price history for each, compute the indicators,
and write results into an `output/` folder:

- `scan_results_<timestamp>.csv` — every scanned ticker with full indicator
  values, for your own spreadsheet/further filtering
- `dashboard_<timestamp>.html` — **open this in your browser.** It's a
  self-contained, sortable, filterable dashboard split into "Short
  candidates" and "Long candidates" tables.

A run over the full ~550-ticker universe typically takes a couple of
minutes, most of it spent downloading price data from Yahoo Finance.

## Customizing the scan

All the thresholds you'd tweak are CLI flags:

```bash
# Only scan the S&P 500, and require RSI 75/25 instead of 70/30
python main.py --universe sp500 --rsi-overbought 75 --rsi-oversold 25

# Exclude anything under $20, and require decent liquidity for options trading
python main.py --min-price 20 --min-avg-volume 1000000

# Wider Bollinger Bands (2.5 standard deviations) and a faster RSI
python main.py --bb-std 2.5 --rsi-period 9

# Add your own watchlist on top of the two indices
python main.py --tickers-file my_watchlist.csv
```

Full option list:

| Flag | Default | Description |
|---|---|---|
| `--universe` | `both` | `sp500`, `nasdaq100`, or `both` |
| `--tickers-file` | — | extra tickers to include (CSV or one-per-line text) |
| `--min-price` | `5.0` | exclude stocks below this price (penny stock filter) |
| `--min-avg-volume` | off | exclude stocks below this 20-day avg. volume |
| `--rsi-period` | `14` | RSI lookback |
| `--rsi-overbought` | `70` | RSI level considered overbought |
| `--rsi-oversold` | `30` | RSI level considered oversold |
| `--bb-period` | `20` | Bollinger Band moving-average period |
| `--bb-std` | `2.0` | Bollinger Band width, in standard deviations |
| `--volume-avg-period` | `20` | Period of the SMA on volume that a spike has to beat |
| `--volume-ratio-min` | `1.0` | Volume / its SMA must be at least this to confirm (1.0 = beats the SMA; try 1.5 for a bigger spike) |
| `--vp-lookback` | `90` | Trading days used to build the volume profile |
| `--vp-rows` | `24` | Price rows in the volume profile |
| `--vp-hvn-min-ratio` | `1.3` | A profile peak counts as an HVN at this multiple of the average row |
| `--min-score` | `3` | Dashboard only lists candidates scoring at least this out of 4 (`4` = full confluence only, `0` = show everything). The CSV always keeps every ticker. |
| `--vp-tolerance-pct` | `1.0` | Close must be within this % of the POC/HVN to count as 'at' the node |
| `--no-earnings` | off | Skip the earnings lookup entirely: no requests, no Earnings column, no earnings columns in the CSV |
| `--earnings-recent-days` | `7` | Flag a candidate `JUST_REPORTED` if its last report was within this many calendar days |
| `--earnings-soon-days` | `14` | Flag a candidate `UPCOMING` if its next report is within this many calendar days |
| `--no-flow` | off | Skip the Whales Scan entirely: no requests, no Whales Scan column, no big_prints columns in the CSV |
| `--flow-tickers` | — | Extra tickers for the Whales Scan, comma-separated (e.g. `PLTR,AAPL`) |
| `--block-min-dollars` | `1000000` | A single trade worth at least this much counts as a big print |
| `--spike-mult` | `10` | Fallback only: flag 1-minute bars with volume at least this multiple of the session's median minute |
| `--history` | `2y` | how much price history to pull (needs enough for the 200-day MA) |
| `--output-dir` | `output` | where to write the CSV/HTML |

## How the ticker lists are fetched

Index membership changes over time (companies get added/removed), so the
tool always pulls a **live** list rather than a hardcoded one:

- **S&P 500**: scrapes Wikipedia's constituent table, falling back to a
  maintained GitHub dataset if that's unreachable.
- **Nasdaq-100**: scrapes Wikipedia, falling back to Slickcharts, falling
  back to a mirrored CSV snapshot as a last resort.

If your machine can't reach any of those (e.g. a locked-down network), pass
your own list with `--tickers-file`.

## A note on the signals

This is a price-only technical screen. It tells you which stocks are
statistically stretched relative to their *own* recent trading range — it
doesn't know about news, earnings, fundamentals, or overall market
conditions, and an "overbought" stock can stay overbought (or get more so)
for a while before reversing. Treat it as a shortlist to research further,
not a trade signal by itself, and this isn't financial advice.
