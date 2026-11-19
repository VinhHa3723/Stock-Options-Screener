#!/usr/bin/env python3
"""
probe_alpaca.py
---------------
One-off check of what your Alpaca plan allows for historical trades, before
building the Whales Scan on it. Pulls every AAPL trade in the most recent full
regular session (9:30-16:00 ET) twice, once with feed=sip and once with
feed=iex, and compares the shares with that day's volume from yfinance.

Reads ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY from .env. The keys are only
sent to Alpaca in request headers; nothing here prints or saves them.

Run with:  python probe_alpaca.py [SYMBOL]
"""

from __future__ import annotations
import os
import sys
import time
from collections import Counter

import pandas as pd
import requests
import yfinance as yf
from pathlib import Path
from dotenv import load_dotenv

TRADES_URL = "https://data.alpaca.markets/v2/stocks/{symbol}/trades"
CONDITIONS_URL = "https://data.alpaca.markets/v2/stocks/meta/conditions/trade"
MARKET_TZ = "America/New_York"
# Free plans can only query SIP data that's at least 15 minutes old.
SIP_DELAY = pd.Timedelta(minutes=16)


def last_full_session(symbol: str) -> tuple[pd.Timestamp, pd.Timestamp, int]:
    """(open, close, yfinance volume) of the latest regular session that has
    already ended at least 16 minutes ago."""
    daily = yf.Ticker(symbol).history(period="10d", interval="1d", auto_adjust=False)
    now = pd.Timestamp.now(tz=MARKET_TZ)
    for day in reversed(daily.index):
        date = day.date()
        start = pd.Timestamp(f"{date} 09:30", tz=MARKET_TZ)
        end = pd.Timestamp(f"{date} 16:00", tz=MARKET_TZ)
        if end + SIP_DELAY <= now:
            return start, end, int(daily.loc[day, "Volume"])
    raise RuntimeError("no finished session in the last 10 days of daily bars")


def fetch_all(session: requests.Session, symbol: str, feed: str,
              start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Page through every trade. Returns status, counts and any error."""
    params = {"start": start.isoformat(), "end": end.isoformat(),
              "feed": feed, "limit": 10000}
    trades = pages = shares = 0
    conditions: Counter = Counter()
    started = time.monotonic()
    while True:
        response = session.get(TRADES_URL.format(symbol=symbol), params=params, timeout=30)
        if response.status_code == 429:
            time.sleep(3)
            continue
        if response.status_code != 200:
            return {"status": response.status_code, "error": response.text[:300],
                    "trades": trades, "shares": shares, "pages": pages}
        body = response.json()
        pages += 1
        for trade in body.get("trades") or []:
            trades += 1
            shares += int(trade["s"])
            conditions[" ".join(trade.get("c") or []) or "(none)"] += 1
        token = body.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    return {"status": 200, "trades": trades, "shares": shares, "pages": pages,
            "seconds": time.monotonic() - started, "conditions": conditions}


def main() -> None:
    symbol = (sys.argv[1] if len(sys.argv) > 1 else "AAPL").upper()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    key_id = os.getenv("ALPACA_API_KEY_ID", "").strip()
    secret = os.getenv("ALPACA_API_SECRET_KEY", "").strip()
    if not key_id or not secret:
        print("Missing ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY in .env, nothing to probe.")
        sys.exit(1)

    session = requests.Session()
    session.headers.update({"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret})

    start, end, volume = last_full_session(symbol)
    print(f"{symbol} session {start:%Y-%m-%d %H:%M} to {end:%H:%M} ET, "
          f"yfinance daily volume {volume:,}\n")

    for feed in ("sip", "iex"):
        result = fetch_all(session, symbol, feed, start, end)
        print(f"feed={feed}: HTTP {result['status']}")
        if result["status"] != 200:
            print(f"  error: {result['error']}\n")
            continue
        share = result["shares"] / volume * 100 if volume else float("nan")
        print(f"  {result['trades']:,} trades over {result['pages']} pages in {result['seconds']:.0f}s")
        print(f"  {result['shares']:,} shares = {share:.1f}% of yfinance volume")
        print("  most common condition sets:")
        for codes, count in result["conditions"].most_common(12):
            print(f"    [{codes}] {count:,}")
        print()

    print("Trade condition codes by tape (from Alpaca's metadata endpoint):")
    for tape in ("A", "B", "C"):
        response = session.get(CONDITIONS_URL, params={"tape": tape}, timeout=30)
        if response.status_code != 200:
            print(f"  tape {tape}: HTTP {response.status_code} {response.text[:200]}")
            continue
        codes = response.json()
        print(f"  tape {tape}: " + "; ".join(f"{k!r}={v}" for k, v in sorted(codes.items())))


if __name__ == "__main__":
    main()
