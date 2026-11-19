"""
whales.py
---------
Whales Scan: large single trades in the most recent regular session, for the
dashboard's candidates (plus any --flow-tickers). Information only: nothing
here touches the score, the signals, the sort order or any existing column.

Two sources:
  1. Alpaca SIP historical trades (needs ALPACA_API_KEY_ID and
     ALPACA_API_SECRET_KEY in .env). Every print from every exchange, so a
     "big print" is one trade worth at least --block-min-dollars.
  2. Fallback when there are no keys or SIP is refused: yfinance 1-minute
     bars, flagging minutes whose volume is a big multiple of the session's
     median minute. These are volume spikes, not individual trades, and
     Yahoo's minute volumes are often wrong (see SUSPECT_SHARE_OF_DAY).

The summarize_* functions, classify_print and TickRule are pure (no network),
so they can be tested with synthetic data.
"""

from __future__ import annotations
import datetime as dt
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

MARKET_TZ = "America/New_York"
ENV_PATH = Path(__file__).resolve().parent / ".env"

ALPACA_DATA_URL = "https://data.alpaca.markets/v2/stocks"
# Without a paid plan, SIP data has to be at least 15 minutes old.
SIP_DELAY = pd.Timedelta(minutes=16)
SESSION_OPEN = dt.time(9, 30)
SESSION_CLOSE = dt.time(16, 0)
# The closing auction prints a moment after 16:00:00 (AAPL's came at
# 16:00:00.759), so the window runs a little past the close. Condition codes
# drop the after-hours prints that also fall in it.
CLOSE_BUFFER = pd.Timedelta(minutes=2)

PAGE_LIMIT = 10000
MAX_WORKERS = 4
MAX_RETRIES = 4
REQUEST_TIMEOUT_SECONDS = 30
# One ticker can't hold up the run for longer than this...
TICKER_TIMEOUT_SECONDS = 120
# ...and the whole step stops here, leaving unfinished tickers blank.
FETCH_BUDGET_SECONDS = 300
# The free plan allows 200 historical requests a minute; stay under it.
REQUESTS_PER_MINUTE = 180

SOURCE_ALPACA = "Alpaca SIP"
SOURCE_MINUTE = "1-minute volume"

TOP_PRINTS = 5
# A side gets "mostly" when it has at least this share of the dollars.
MOSTLY_SHARE = 0.6

# Fallback: the first and last minutes of a session are heavy every day.
OPEN_MINUTES = 5
CLOSE_MINUTES = 10
# Yahoo's 1-minute volumes are often wrong: on 2026-11-17 it put 20.7M AAPL
# shares in the 15:04 minute, where the consolidated tape had 44K. A single
# minute holding more than this share of the whole day's volume is treated as
# bad data and dropped.
SUSPECT_SHARE_OF_DAY = 0.10

# CSV columns. For the 1-minute fallback, count/dollars describe the spikes
# and buy/sell hold the up/down minutes' dollars.
WHALE_FIELDS = [
    "big_prints_count",
    "big_prints_dollars",
    "big_prints_buy_dollars",
    "big_prints_sell_dollars",
    "big_prints_source",
]
# Everything the dashboard's detail panel needs. A dict per ticker, so it
# rides along in the results but isn't a CSV column (write_csv drops it).
DETAIL_FIELD = "big_prints_detail"

# Trade condition codes (Alpaca's /v2/stocks/meta/conditions/trade, tapes A,
# B and C). Opening/closing auction crosses are labelled, not counted as
# ordinary trades.
AUCTION_CODES = {
    "O": "opening auction",
    "5": "reopening auction",
    "6": "closing auction",
}
# Prints that don't reflect a live trade at that price and time, so they're
# left out entirely.
EXCLUDED_CODES = {
    "4": "derivatively priced",
    "W": "average price trade",
    "7": "qualified contingent trade (priced with another instrument)",
    "V": "contingent trade",
    "Z": "sold out of sequence",
    "U": "extended hours, sold out of sequence",
    "L": "sold last (late report)",
    "G": "bunched sold trade (late report)",
    "P": "prior reference price",
    "1": "stopped stock (price agreed earlier)",
    "C": "cash sale (special settlement)",
    "N": "next day settlement",
    "R": "seller's option settlement",
    "9": "corrected consolidated close",
    "T": "extended hours trade",
    # The listing market reports each auction twice: once as the cross
    # (O / 6, kept and labelled) and again as the official open/close.
    "Q": "official open (repeat of the opening auction)",
    "M": "official close (repeat of the closing auction)",
}
# On tapes A and B, "B" is an average price trade. On tape C it's a bunched
# trade, which is a real trade, so it's kept there.
AB_TAPE_EXCLUDED_CODES = {"B": "average price trade (tapes A/B)"}


# --------------------------------------------------------------------------
# Pure logic: no network
# --------------------------------------------------------------------------

def classify_print(conditions, tape: str | None = None, correction: str | None = None) -> str:
    """'exclude', 'auction' or 'regular' for one print. `correction` is
    Alpaca's `u` field: any value (canceled, incorrect, corrected) means the
    print can't be taken at face value."""
    if correction:
        return "exclude"
    codes = set(conditions or [])
    if codes & EXCLUDED_CODES.keys():
        return "exclude"
    if tape in ("A", "B") and codes & AB_TAPE_EXCLUDED_CODES.keys():
        return "exclude"
    if codes & AUCTION_CODES.keys():
        return "auction"
    return "regular"


def _auction_label(conditions) -> str:
    for code in conditions or []:
        if code in AUCTION_CODES:
            return AUCTION_CODES[code]
    return "auction"


class TickRule:
    """Likely side of each trade, by the tick rule: above the last different
    price is a likely buy, below it a likely sell. A repeated price keeps the
    side of the move into it. Before the first price change it's unclear.
    This is an estimate, not who actually initiated the trade."""

    def __init__(self) -> None:
        self.last: float | None = None
        self.reference: float | None = None

    def side(self, price: float) -> str:
        if self.last is not None and price != self.last:
            self.reference = self.last
        self.last = price
        if self.reference is None:
            return "unclear"
        return "buy" if price > self.reference else "sell"


def _market_time(timestamp) -> str:
    return pd.Timestamp(timestamp).tz_convert(MARKET_TZ).strftime("%H:%M:%S")


def _empty_summary(source: str) -> dict:
    return {
        "big_prints_count": 0,
        "big_prints_dollars": 0,
        "big_prints_buy_dollars": 0,
        "big_prints_sell_dollars": 0,
        "big_prints_source": source,
    }


def _mostly(buy: float, sell: float, total: float) -> str:
    """'buy', 'sell' or 'mixed' by share of the dollars."""
    if total <= 0:
        return "mixed"
    if buy / total >= MOSTLY_SHARE:
        return "buy"
    if sell / total >= MOSTLY_SHARE:
        return "sell"
    return "mixed"


def summarize_trades(trades, min_dollars: float, top: int = TOP_PRINTS) -> dict:
    """Big prints from an iterable of Alpaca trade dicts (t, x, p, s, c, z,
    u), in time order. Returns the WHALE_FIELDS plus DETAIL_FIELD.

    Every regular print feeds the tick rule, so a big print's side comes from
    the trades just before it. Auction prints are kept apart (listed, not
    counted, no side), and excluded prints are dropped, though big ones are
    counted so the dashboard can say how many were left out."""
    rule = TickRule()
    big: list[dict] = []
    auctions: list[dict] = []
    excluded_big = 0
    seen = 0
    dollars_by_side = {"buy": 0.0, "sell": 0.0, "unclear": 0.0}

    for trade in trades:
        seen += 1
        price = float(trade["p"])
        size = int(trade["s"])
        dollars = price * size
        kind = classify_print(trade.get("c"), trade.get("z"), trade.get("u"))
        if kind == "exclude":
            excluded_big += dollars >= min_dollars
            continue
        if kind == "auction":
            if dollars >= min_dollars:
                auctions.append({
                    "time": _market_time(trade["t"]), "price": price, "shares": size,
                    "dollars": dollars, "side": "auction", "exchange": trade.get("x"),
                    "auction": _auction_label(trade.get("c")),
                })
            continue
        side = rule.side(price)
        if dollars >= min_dollars:
            dollars_by_side[side] += dollars
            big.append({
                "time": _market_time(trade["t"]), "price": price, "shares": size,
                "dollars": dollars, "side": side, "exchange": trade.get("x"), "auction": None,
            })

    total = sum(dollars_by_side.values())
    fields = _empty_summary(SOURCE_ALPACA)
    fields.update(
        big_prints_count=len(big),
        big_prints_dollars=round(total),
        big_prints_buy_dollars=round(dollars_by_side["buy"]),
        big_prints_sell_dollars=round(dollars_by_side["sell"]),
    )
    fields[DETAIL_FIELD] = {
        "source": SOURCE_ALPACA,
        "min_dollars": min_dollars,
        "unclear_dollars": round(dollars_by_side["unclear"]),
        "mostly": _mostly(dollars_by_side["buy"], dollars_by_side["sell"], total),
        "top": sorted(big, key=lambda p: p["dollars"], reverse=True)[:top],
        "auctions": auctions,
        "excluded_big": int(excluded_big),
        "trades_seen": seen,
    }
    return fields


def summarize_minute_spikes(
    bars: pd.DataFrame,
    spike_mult: float,
    daily_volume: float | None = None,
    top: int = TOP_PRINTS,
) -> dict | None:
    """Volume spikes from one regular session of 1-minute bars (index of
    minute timestamps in New York time, columns Open/Close/Volume). A spike
    is a minute with volume >= spike_mult x the session's median minute.
    Returns None without bars.

    Minutes in the first OPEN_MINUTES / last CLOSE_MINUTES are labelled open /
    close, since they're heavy every day. Minutes holding more than
    SUSPECT_SHARE_OF_DAY of the day's volume are dropped as bad data."""
    if bars is None or bars.empty:
        return None
    bars = bars.dropna(subset=["Volume"]).sort_index()
    if bars.empty:
        return None
    median = float(bars["Volume"].median())

    suspect = pd.Series(False, index=bars.index)
    if daily_volume and daily_volume > 0:
        suspect = bars["Volume"] > SUSPECT_SHARE_OF_DAY * daily_volume
    flagged = bars[(bars["Volume"] >= spike_mult * median) & ~suspect] if median > 0 else bars.iloc[0:0]

    first, last = bars.index.min(), bars.index.max()
    spikes = []
    for when, bar in flagged.iterrows():
        if when < first + pd.Timedelta(minutes=OPEN_MINUTES):
            window = "open"
        elif when > last - pd.Timedelta(minutes=CLOSE_MINUTES):
            window = "close"
        else:
            window = ""
        if bar["Close"] > bar["Open"]:
            direction = "up"
        elif bar["Close"] < bar["Open"]:
            direction = "down"
        else:
            direction = "flat"
        volume = int(bar["Volume"])
        spikes.append({
            "time": pd.Timestamp(when).tz_convert(MARKET_TZ).strftime("%H:%M"),
            "volume": volume,
            "multiple": round(volume / median, 1),
            "dollars": volume * float(bar["Close"]),
            "direction": direction,
            "window": window,
        })

    up = sum(s["dollars"] for s in spikes if s["direction"] == "up")
    down = sum(s["dollars"] for s in spikes if s["direction"] == "down")
    total = sum(s["dollars"] for s in spikes)
    fields = _empty_summary(SOURCE_MINUTE)
    fields.update(
        big_prints_count=len(spikes),
        big_prints_dollars=round(total),
        big_prints_buy_dollars=round(up),
        big_prints_sell_dollars=round(down),
    )
    fields[DETAIL_FIELD] = {
        "source": SOURCE_MINUTE,
        "spike_mult": spike_mult,
        "median_volume": round(median),
        "mostly": _mostly(up, down, total),
        "top": sorted(spikes, key=lambda s: s["dollars"], reverse=True)[:top],
        "suspect_minutes": int(suspect.sum()),
    }
    return fields


def session_window(
    session_date: dt.date, now: pd.Timestamp
) -> tuple[pd.Timestamp, pd.Timestamp, bool] | None:
    """(start, end, still open) for Alpaca's trades query: 9:30 ET to just
    after 16:00, or to now minus SIP_DELAY while the session is running. None
    if nothing in the session is old enough yet."""
    start = pd.Timestamp(dt.datetime.combine(session_date, SESSION_OPEN), tz=MARKET_TZ)
    close = pd.Timestamp(dt.datetime.combine(session_date, SESSION_CLOSE), tz=MARKET_TZ)
    end = min(close + CLOSE_BUFFER, now.tz_convert(MARKET_TZ) - SIP_DELAY)
    if end <= start:
        return None
    return start, end, end < close


def flow_targets(results: pd.DataFrame, min_score: int, flow_tickers: list[str]) -> list[str]:
    """Dashboard candidates (a side and a high enough score), then any
    --flow-tickers, without repeats."""
    mask = results["side"].isin(["SHORT", "LONG"]) & (results["score"] >= min_score)
    targets = list(dict.fromkeys(results.loc[mask, "ticker"].tolist()))
    for ticker in flow_tickers:
        if ticker not in targets:
            targets.append(ticker)
    return targets


def parse_flow_tickers(text: str | None) -> list[str]:
    """'pltr, AAPL,,msft' -> ['PLTR', 'AAPL', 'MSFT']."""
    if not text:
        return []
    return list(dict.fromkeys(t.strip().upper() for t in text.split(",") if t.strip()))


def merge_whales(results: pd.DataFrame, fields_by_ticker: dict[str, dict]) -> pd.DataFrame:
    """Return a copy of results with the Whales Scan columns at the end.
    Tickers without fields stay blank."""
    merged = results.copy()
    for field in WHALE_FIELDS + [DETAIL_FIELD]:
        merged[field] = pd.Series(
            [fields_by_ticker.get(t, {}).get(field) for t in merged["ticker"]],
            index=merged.index,
            dtype=object,
        )
    return merged


# --------------------------------------------------------------------------
# Alpaca SIP
# --------------------------------------------------------------------------

class AlpacaError(RuntimeError):
    def __init__(self, status: int | None, message: str):
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status


def load_keys() -> tuple[str, str] | None:
    """(key id, secret) from .env or the environment, or None if missing.
    Never printed or logged anywhere."""
    load_dotenv(ENV_PATH)
    key_id = os.getenv("ALPACA_API_KEY_ID", "").strip()
    secret = os.getenv("ALPACA_API_SECRET_KEY", "").strip()
    return (key_id, secret) if key_id and secret else None


class RateLimiter:
    """Spaces requests out across all threads to stay under a per-minute cap."""

    def __init__(self, per_minute: int) -> None:
        self.interval = 60.0 / per_minute
        self.next_slot = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
        if slot > now:
            time.sleep(slot - now)


def _retry_delay(response: requests.Response | None, attempt: int) -> float:
    """Seconds to wait before retrying: what a 429 asks for, else backoff."""
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after and retry_after.isdigit():
            return float(retry_after)
        reset = response.headers.get("X-RateLimit-Reset")
        if response.status_code == 429 and reset and reset.isdigit():
            return max(1.0, float(reset) - time.time())
    return float(2 ** attempt)


def _get_json(session: requests.Session, url: str, params: dict, deadline: float,
              limiter: RateLimiter, sleep=time.sleep) -> dict:
    """GET with retries on 429 / 5xx / connection errors, giving up at the
    deadline. Other errors raise AlpacaError straight away."""
    for attempt in range(MAX_RETRIES + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("ticker time limit reached")
        limiter.wait()
        response = None
        try:
            response = session.get(url, params=params,
                                   timeout=min(REQUEST_TIMEOUT_SECONDS, max(remaining, 1)))
        except (requests.ConnectionError, requests.Timeout):
            pass
        else:
            if response.status_code == 200:
                return response.json()
            if response.status_code != 429 and response.status_code < 500:
                try:
                    message = response.json().get("message", response.text)
                except ValueError:
                    message = response.text
                raise AlpacaError(response.status_code, str(message)[:200])
        if attempt == MAX_RETRIES:
            break
        delay = _retry_delay(response, attempt)
        if time.monotonic() + delay >= deadline:
            break
        sleep(delay)
    status = response.status_code if response is not None else None
    raise AlpacaError(status, "gave up after retries")


def iter_trades(session: requests.Session, symbol: str, start: pd.Timestamp, end: pd.Timestamp,
                deadline: float, limiter: RateLimiter, get_json=_get_json):
    """Every SIP trade for one symbol in [start, end], following
    next_page_token, in time order."""
    url = f"{ALPACA_DATA_URL}/{symbol}/trades"
    params = {"start": start.isoformat(), "end": end.isoformat(), "feed": "sip",
              "limit": PAGE_LIMIT, "sort": "asc"}
    while True:
        body = get_json(session, url, dict(params), deadline, limiter)
        yield from body.get("trades") or []
        token = body.get("next_page_token")
        if not token:
            return
        params["page_token"] = token


def _alpaca_session(keys: tuple[str, str]) -> requests.Session:
    session = requests.Session()
    session.headers.update({"APCA-API-KEY-ID": keys[0], "APCA-API-SECRET-KEY": keys[1]})
    return session


def check_sip_access(session: requests.Session, start: pd.Timestamp, end: pd.Timestamp,
                     limiter: RateLimiter, symbol: str = "SPY") -> str | None:
    """None if one SIP trade can be read, else why not (wrong keys, plan).
    Asks for SPY, so an unusual ticker's own error isn't taken for a refusal."""
    url = f"{ALPACA_DATA_URL}/{symbol}/trades"
    params = {"start": start.isoformat(), "end": end.isoformat(), "feed": "sip", "limit": 1}
    try:
        _get_json(session, url, params, time.monotonic() + 60, limiter)
    except AlpacaError as e:
        if e.status in (401, 403, 422):
            return str(e)
        raise
    return None


def exchange_names(session: requests.Session, limiter: RateLimiter) -> dict[str, str]:
    """{exchange code: name}, or {} if Alpaca's list can't be fetched."""
    try:
        return _get_json(session, f"{ALPACA_DATA_URL}/meta/exchanges", {},
                         time.monotonic() + 30, limiter)
    except Exception:
        return {}


def _fetch_one_alpaca(session, symbol, start, end, min_dollars, limiter, run_deadline) -> dict:
    deadline = min(time.monotonic() + TICKER_TIMEOUT_SECONDS, run_deadline)
    return summarize_trades(iter_trades(session, symbol, start, end, deadline, limiter), min_dollars)


def _run_pool(tickers: list[str], work, label: str) -> tuple[dict[str, dict], list[str]]:
    """Run work(ticker) on MAX_WORKERS threads under FETCH_BUDGET_SECONDS.
    Returns ({ticker: fields}, failed tickers)."""
    results: dict[str, dict] = {}
    failed: list[str] = []
    executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    futures = {executor.submit(work, t): t for t in tickers}
    done = 0
    try:
        for future in as_completed(futures, timeout=FETCH_BUDGET_SECONDS + 10):
            ticker = futures[future]
            done += 1
            try:
                results[ticker] = future.result()
            except Exception as e:
                failed.append(ticker)
                print(f"[whales] {ticker} failed: {e}", file=sys.stderr)
            if done % 10 == 0 or done == len(tickers):
                print(f"[whales] {done}/{len(tickers)} done ({label})", file=sys.stderr)
    except FuturesTimeoutError:
        unfinished = [t for f, t in futures.items() if not f.done()]
        failed.extend(unfinished)
        print(f"[whales] Stopped at the time budget; {len(unfinished)} tickers left blank.",
              file=sys.stderr)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    return results, failed


def fetch_alpaca(tickers: list[str], start: pd.Timestamp, end: pd.Timestamp,
                 min_dollars: float, keys: tuple[str, str]) -> tuple[dict[str, dict], list[str], str | None]:
    """({ticker: fields}, failed tickers, reason SIP can't be used or None)."""
    session = _alpaca_session(keys)
    limiter = RateLimiter(REQUESTS_PER_MINUTE)
    refused = check_sip_access(session, start, end, limiter)
    if refused:
        return {}, [], refused
    names = exchange_names(session, limiter)
    run_deadline = time.monotonic() + FETCH_BUDGET_SECONDS

    def work(ticker: str) -> dict:
        fields = _fetch_one_alpaca(session, ticker, start, end, min_dollars, limiter, run_deadline)
        for print_ in fields[DETAIL_FIELD]["top"] + fields[DETAIL_FIELD]["auctions"]:
            print_["exchange"] = names.get(print_["exchange"], print_["exchange"])
        return fields

    results, failed = _run_pool(tickers, work, SOURCE_ALPACA)
    return results, failed, None


# --------------------------------------------------------------------------
# Fallback: yfinance 1-minute bars
# --------------------------------------------------------------------------

def _frame_for(raw: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker not in raw.columns.get_level_values(0):
            return None
        raw = raw[ticker]
    frame = raw.dropna(subset=["Volume"])
    return frame if not frame.empty else None


def _regular_session(bars: pd.DataFrame, session_date: dt.date) -> pd.DataFrame:
    index = bars.index
    index = index.tz_localize(MARKET_TZ) if index.tz is None else index.tz_convert(MARKET_TZ)
    bars = bars.set_axis(index)
    times = index.time
    keep = (index.date == session_date) & (times >= SESSION_OPEN) & (times < SESSION_CLOSE)
    return bars[keep]


def fetch_minute_spikes(tickers: list[str], session_date: dt.date,
                        spike_mult: float) -> tuple[dict[str, dict], list[str]]:
    """({ticker: fields}, failed tickers) from yfinance 1-minute bars."""
    start, end = session_date, session_date + dt.timedelta(days=1)
    common = dict(start=str(start), end=str(end), group_by="ticker", auto_adjust=False,
                  threads=True, progress=False)
    minutes = yf.download(tickers=tickers, interval="1m", prepost=False, **common)
    daily = yf.download(tickers=tickers, interval="1d", **common)

    results, failed = {}, []
    for ticker in tickers:
        bars = _frame_for(minutes, ticker)
        if bars is None:
            failed.append(ticker)
            continue
        day = _frame_for(daily, ticker)
        daily_volume = float(day["Volume"].iloc[-1]) if day is not None else None
        fields = summarize_minute_spikes(_regular_session(bars, session_date), spike_mult, daily_volume)
        if fields is None:
            failed.append(ticker)
        else:
            results[ticker] = fields
    if failed:
        print(f"[whales] No 1-minute bars for: {', '.join(failed[:20])}"
              f"{' ...' if len(failed) > 20 else ''}", file=sys.stderr)
    return results, failed


# --------------------------------------------------------------------------
# Glue
# --------------------------------------------------------------------------

def _session_date(results: pd.DataFrame) -> dt.date:
    """The latest daily bar's date, as recorded by run_screen. Falls back to
    SPY's latest daily bar if it's missing."""
    recorded = results.attrs.get("session_date")
    if recorded is not None:
        return pd.Timestamp(recorded).date()
    spy = yf.Ticker("SPY").history(period="10d", interval="1d")
    return spy.index[-1].date()


def _session_label(session_date: dt.date, end: pd.Timestamp | None, still_open: bool) -> str:
    label = f"{session_date:%b} {session_date.day} session"
    if still_open and end is not None:
        label += f" through {end.tz_convert(MARKET_TZ):%H:%M} ET (still open)"
    return label


def add_whales(
    results: pd.DataFrame,
    min_score: int,
    flow_tickers: list[str] | None = None,
    min_dollars: float = 1_000_000,
    spike_mult: float = 10.0,
    now: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Run the Whales Scan and merge it into results. Returns (results with
    the WHALE_FIELDS and DETAIL_FIELD added, info for the dashboard and the
    console). If anything goes wrong the scan carries on with blank columns."""
    flow_tickers = flow_tickers or []
    info = {"source": None, "session_label": "", "min_dollars": min_dollars,
            "spike_mult": spike_mult, "flow_tickers": flow_tickers, "fields": {},
            "failed": [], "seconds": 0.0, "notice": None}
    started = time.monotonic()
    try:
        targets = flow_targets(results, min_score, flow_tickers)
        if not targets:
            info["notice"] = "Whales Scan: no candidates to check."
            return merge_whales(results, {}), info

        session_date = _session_date(results)
        now = now if now is not None else pd.Timestamp.now(tz=MARKET_TZ)
        keys = load_keys()
        window = session_window(session_date, now)
        fields: dict[str, dict] = {}
        failed: list[str] = []

        if keys is None:
            info["notice"] = ("Whales Scan: no Alpaca keys in .env, so using 1-minute volume "
                              "spikes instead of individual trades (see README).")
        elif window is None:
            info["notice"] = ("Whales Scan: no SIP data old enough yet for this session, "
                              "so using 1-minute volume spikes.")
        else:
            start, end, still_open = window
            print(f"[whales] Fetching Alpaca SIP trades for {len(targets)} tickers...", file=sys.stderr)
            fields, failed, refused = fetch_alpaca(targets, start, end, min_dollars, keys)
            if refused:
                info["notice"] = (f"Whales Scan: Alpaca refused SIP data ({refused}), "
                                  "so using 1-minute volume spikes.")
            else:
                info["source"] = SOURCE_ALPACA
                info["session_label"] = _session_label(session_date, end, still_open)

        if info["source"] is None:
            print(f"[whales] Fetching 1-minute bars for {len(targets)} tickers...", file=sys.stderr)
            fields, failed = fetch_minute_spikes(targets, session_date, spike_mult)
            info["source"] = SOURCE_MINUTE
            info["session_label"] = _session_label(session_date, None, False)

        info["fields"], info["failed"] = fields, failed
        return merge_whales(results, fields), info
    except Exception as e:
        info["notice"] = f"Whales Scan: skipped, lookup failed: {e}"
        return merge_whales(results, {}), info
    finally:
        info["seconds"] = time.monotonic() - started
        print(f"[whales] Finished in {info['seconds']:.1f}s.", file=sys.stderr)


def console_summary(info: dict) -> str:
    """The one-line console summary."""
    fields = info["fields"]
    hits = sum(1 for f in fields.values() if f.get("big_prints_count"))
    # "tickers", since --flow-tickers can add names that aren't candidates.
    checked = f"{len(fields)} checked"
    if info["source"] == SOURCE_ALPACA:
        return (f"Whales Scan: {hits} tickers with prints >= ${info['min_dollars']:,.0f}, "
                f"{checked} (source: {SOURCE_ALPACA})")
    if info["source"] == SOURCE_MINUTE:
        return (f"Whales Scan: {hits} tickers with 1-minute volume spikes >= "
                f"{info['spike_mult']:g}x the median minute, {checked} (source: {SOURCE_MINUTE})")
    return info["notice"] or "Whales Scan: skipped."
