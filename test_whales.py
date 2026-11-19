"""
test_whales.py
--------------
Unit tests for the Whales Scan, with synthetic trades, synthetic minute bars
and fake HTTP responses. Nothing here touches the network or reads .env.

Run with:  python -m unittest test_whales -v
"""

from __future__ import annotations
import datetime as dt
import os
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import whales
from earnings import ALL_FIELDS
from report import write_csv, write_html_dashboard
from whales import (
    DETAIL_FIELD,
    SOURCE_ALPACA,
    SOURCE_MINUTE,
    WHALE_FIELDS,
    AlpacaError,
    RateLimiter,
    TickRule,
    classify_print,
    console_summary,
    flow_targets,
    iter_trades,
    merge_whales,
    parse_flow_tickers,
    session_window,
    summarize_minute_spikes,
    summarize_trades,
)

NY = "America/New_York"
DAY = dt.date(2026, 11, 17)
MILLION = 1_000_000


def trade(seconds: int, price: float, size: int, codes=("@",), tape="C", exchange="Q", u=None):
    """An Alpaca trade dict, `seconds` after 10:00 ET on DAY."""
    when = pd.Timestamp(f"{DAY} 10:00", tz=NY) + pd.Timedelta(seconds=seconds)
    t = {"t": when.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "x": exchange,
         "p": price, "s": size, "c": list(codes), "z": tape, "i": seconds}
    if u:
        t["u"] = u
    return t


class Conditions(unittest.TestCase):
    def test_regular_prints(self):
        for codes in (["@"], [" "], ["@", "F"], ["@", "I"], ["@", "X"], []):
            self.assertEqual(classify_print(codes, "C"), "regular", codes)

    def test_auctions_are_labelled(self):
        self.assertEqual(classify_print(["@", "O", "X"], "C"), "auction")
        self.assertEqual(classify_print(["@", "6", "X"], "C"), "auction")
        self.assertEqual(classify_print(["@", "5"], "A"), "auction")

    def test_excluded_codes(self):
        for code in ("4", "W", "7", "V", "Z", "U", "L", "G", "P", "1", "C", "N", "R", "9", "T", "Q", "M"):
            with self.subTest(code):
                self.assertEqual(classify_print(["@", code], "C"), "exclude")

    def test_official_close_repeat_is_excluded_but_the_cross_is_kept(self):
        # How Nasdaq reported AAPL's closing auction on 2026-11-17.
        self.assertEqual(classify_print(["@", "6", "X"], "C"), "auction")
        self.assertEqual(classify_print(["@", "M"], "C"), "exclude")

    def test_b_depends_on_the_tape(self):
        self.assertEqual(classify_print([" ", "B"], "A"), "exclude")   # average price
        self.assertEqual(classify_print([" ", "B"], "B"), "exclude")
        self.assertEqual(classify_print(["@", "B"], "C"), "regular")   # bunched trade

    def test_corrected_and_canceled_prints_are_excluded(self):
        for u in ("canceled", "incorrect", "corrected"):
            self.assertEqual(classify_print(["@"], "C", u), "exclude", u)


class TickRules(unittest.TestCase):
    def sides(self, prices):
        rule = TickRule()
        return [rule.side(p) for p in prices]

    def test_upticks_and_downticks(self):
        self.assertEqual(self.sides([10.0, 10.1, 10.05]), ["unclear", "buy", "sell"])

    def test_repeated_prices_keep_the_last_move(self):
        self.assertEqual(self.sides([10.0, 10.1, 10.1, 10.1, 10.0, 10.0]),
                         ["unclear", "buy", "buy", "buy", "sell", "sell"])

    def test_unclear_until_the_price_first_moves(self):
        self.assertEqual(self.sides([10.0, 10.0, 10.0, 9.9]), ["unclear", "unclear", "unclear", "sell"])


class SummarizeTrades(unittest.TestCase):
    def test_dollar_threshold_is_inclusive(self):
        s = summarize_trades([
            trade(0, 100.0, 9_999),      # $999,900: below
            trade(1, 100.0, 10_000),     # $1,000,000: counts
            trade(2, 100.0, 20_000),     # $2,000,000: counts
        ], MILLION)
        self.assertEqual(s["big_prints_count"], 2)
        self.assertEqual(s["big_prints_dollars"], 3_000_000)
        self.assertEqual(s["big_prints_source"], SOURCE_ALPACA)

    def test_small_trades_set_the_side_of_a_big_print(self):
        s = summarize_trades([
            trade(0, 50.00, 100),
            trade(1, 50.05, 100),
            trade(2, 50.05, 40_000),     # zero-uptick: likely buy
            trade(3, 50.00, 100),
            trade(4, 50.00, 30_000),     # zero-downtick: likely sell
        ], MILLION)
        self.assertEqual(s["big_prints_buy_dollars"], round(50.05 * 40_000))
        self.assertEqual(s["big_prints_sell_dollars"], round(50.00 * 30_000))
        sides = [p["side"] for p in s[DETAIL_FIELD]["top"]]
        self.assertEqual(sides, ["buy", "sell"])

    def test_first_big_print_with_no_prior_move_is_unclear(self):
        s = summarize_trades([trade(0, 100.0, 50_000)], MILLION)
        self.assertEqual(s[DETAIL_FIELD]["unclear_dollars"], 5_000_000)
        self.assertEqual(s[DETAIL_FIELD]["mostly"], "mixed")

    def test_auctions_are_listed_apart_and_not_counted(self):
        s = summarize_trades([
            trade(0, 100.0, 100),
            trade(1, 101.0, 30_000, codes=("@", "6", "X")),   # closing cross
            trade(1, 101.0, 30_000, codes=("@", "M")),        # its official-close repeat
            trade(2, 99.0, 100),
        ], MILLION)
        self.assertEqual(s["big_prints_count"], 0)
        auctions = s[DETAIL_FIELD]["auctions"]
        self.assertEqual(len(auctions), 1)
        self.assertEqual(auctions[0]["auction"], "closing auction")
        self.assertEqual(auctions[0]["side"], "auction")

    def test_auction_doesnt_move_the_tick_reference(self):
        s = summarize_trades([
            trade(0, 100.0, 100),
            trade(1, 100.5, 100),
            trade(2, 90.0, 100, codes=("@", "O")),    # opening print far away
            trade(3, 100.5, 20_000),                  # still a zero-uptick vs 100.0
        ], MILLION)
        self.assertEqual(s[DETAIL_FIELD]["top"][0]["side"], "buy")

    def test_excluded_prints_dont_count_or_set_sides(self):
        s = summarize_trades([
            trade(0, 100.0, 100),
            trade(1, 120.0, 50_000, codes=("@", "4")),         # derivatively priced
            trade(2, 100.0, 50_000, codes=("@", "W")),         # average price
            trade(3, 100.0, 50_000, u="corrected"),            # corrected
            trade(4, 99.0, 20_000),                            # sell vs 100.0, not vs 120
        ], MILLION)
        self.assertEqual(s["big_prints_count"], 1)
        self.assertEqual(s["big_prints_sell_dollars"], 1_980_000)
        self.assertEqual(s[DETAIL_FIELD]["excluded_big"], 3)

    def test_top_five_by_dollars_with_details(self):
        trades = [trade(0, 10.0, 100)] + [trade(i, 10.0 + i / 100, 100_000 + i * 1_000) for i in range(1, 9)]
        s = summarize_trades(trades, MILLION)
        top = s[DETAIL_FIELD]["top"]
        self.assertEqual(len(top), 5)
        self.assertEqual([p["shares"] for p in top], [108_000, 107_000, 106_000, 105_000, 104_000])
        self.assertEqual(top[0]["time"], "10:00:08")
        self.assertEqual(top[0]["exchange"], "Q")
        self.assertIsNone(top[0]["auction"])

    def test_mostly_needs_sixty_percent(self):
        buys = [trade(0, 10.0, 100), trade(1, 10.1, 100_000)]                       # $1.01M buy
        sells = [trade(2, 10.0, 100), trade(3, 10.0, 100_000)]                      # $1.0M sell
        self.assertEqual(summarize_trades(buys + sells, MILLION)[DETAIL_FIELD]["mostly"], "mixed")
        more_buys = buys + [trade(4, 10.2, 100_000)] + sells
        self.assertEqual(summarize_trades(more_buys, MILLION)[DETAIL_FIELD]["mostly"], "buy")


class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body if body is not None else {}
        self.headers = headers or {}
        self.text = str(self._body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(dict(params or {}))
        return self.responses.pop(0)


FAST = RateLimiter(10**9)


class Paging(unittest.TestCase):
    def test_follows_page_tokens_in_order(self):
        session = FakeSession([
            FakeResponse(200, {"trades": [trade(0, 1.0, 1), trade(1, 1.0, 1)], "next_page_token": "p2"}),
            FakeResponse(200, {"trades": [trade(2, 1.0, 1)], "next_page_token": "p3"}),
            FakeResponse(200, {"trades": [trade(3, 1.0, 1)], "next_page_token": None}),
        ])
        start = pd.Timestamp(f"{DAY} 09:30", tz=NY)
        got = list(iter_trades(session, "AAPL", start, start + pd.Timedelta(hours=7),
                               deadline=float("inf"), limiter=FAST))
        self.assertEqual([t["i"] for t in got], [0, 1, 2, 3])
        self.assertEqual([c.get("page_token") for c in session.calls], [None, "p2", "p3"])
        for call in session.calls:
            self.assertEqual((call["feed"], call["limit"], call["sort"]), ("sip", 10000, "asc"))

    def test_retries_429_and_5xx_with_backoff(self):
        session = FakeSession([
            FakeResponse(429, headers={"Retry-After": "3"}),
            FakeResponse(503),
            FakeResponse(200, {"trades": [], "next_page_token": None}),
        ])
        waits = []
        body = whales._get_json(session, "url", {}, float("inf"), FAST, sleep=waits.append)
        self.assertEqual(body["trades"], [])
        self.assertEqual(waits, [3.0, 2.0])   # Retry-After, then 2 ** attempt

    def test_gives_up_after_max_retries(self):
        session = FakeSession([FakeResponse(500)] * (whales.MAX_RETRIES + 1))
        with self.assertRaises(AlpacaError):
            whales._get_json(session, "url", {}, float("inf"), FAST, sleep=lambda s: None)
        self.assertEqual(len(session.calls), whales.MAX_RETRIES + 1)

    def test_permission_errors_fail_straight_away(self):
        session = FakeSession([FakeResponse(403, {"message": "subscription does not permit querying recent SIP data"})])
        with self.assertRaises(AlpacaError) as caught:
            whales._get_json(session, "url", {}, float("inf"), FAST, sleep=lambda s: None)
        self.assertEqual(caught.exception.status, 403)
        self.assertIn("subscription", str(caught.exception))
        self.assertEqual(len(session.calls), 1)

    def test_ticker_deadline_stops_paging(self):
        session = FakeSession([FakeResponse(200, {"trades": [trade(0, 1.0, 1)], "next_page_token": "p2"})])
        start = pd.Timestamp(f"{DAY} 09:30", tz=NY)
        trades = iter_trades(session, "AAPL", start, start, deadline=0.0, limiter=FAST)
        with self.assertRaises(TimeoutError):
            list(trades)


class Keys(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patches = [
            mock.patch.object(whales, "ENV_PATH", Path(self.tmp.name) / ".env"),
            mock.patch.dict(os.environ, {}, clear=False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("ALPACA_API_KEY_ID", None)
        os.environ.pop("ALPACA_API_SECRET_KEY", None)

    def test_missing_or_blank_keys_are_none(self):
        self.assertIsNone(whales.load_keys())
        (Path(self.tmp.name) / ".env").write_text("ALPACA_API_KEY_ID=\nALPACA_API_SECRET_KEY=\n")
        self.assertIsNone(whales.load_keys())

    def test_keys_come_from_the_env_file(self):
        (Path(self.tmp.name) / ".env").write_text("ALPACA_API_KEY_ID=abc\nALPACA_API_SECRET_KEY=xyz\n")
        self.assertEqual(whales.load_keys(), ("abc", "xyz"))

    def test_missing_keys_fall_back_to_minute_bars_with_a_notice(self):
        results = results_frame()
        spikes = {"AAA": minute_fields()}
        with mock.patch.object(whales, "fetch_alpaca") as alpaca, \
             mock.patch.object(whales, "fetch_minute_spikes", return_value=(spikes, [])) as minutes:
            merged, info = whales.add_whales(results, 3, now=pd.Timestamp(f"{DAY} 20:00", tz=NY))
        alpaca.assert_not_called()
        minutes.assert_called_once()
        self.assertEqual(info["source"], SOURCE_MINUTE)
        self.assertIn("no Alpaca keys", info["notice"])
        self.assertEqual(merged.loc[0, "big_prints_source"], SOURCE_MINUTE)
        self.assertNotIn("abc", str(info))

    def test_sip_refusal_falls_back_too(self):
        (Path(self.tmp.name) / ".env").write_text("ALPACA_API_KEY_ID=abc\nALPACA_API_SECRET_KEY=xyz\n")
        with mock.patch.object(whales, "fetch_alpaca", return_value=({}, [], "HTTP 403: no SIP")), \
             mock.patch.object(whales, "fetch_minute_spikes", return_value=({}, [])):
            _, info = whales.add_whales(results_frame(), 3, now=pd.Timestamp(f"{DAY} 20:00", tz=NY))
        self.assertEqual(info["source"], SOURCE_MINUTE)
        self.assertIn("refused", info["notice"])
        self.assertNotIn("xyz", info["notice"])

    def test_a_total_failure_leaves_blank_columns(self):
        with mock.patch.object(whales, "fetch_minute_spikes", side_effect=RuntimeError("boom")):
            merged, info = whales.add_whales(results_frame(), 3, now=pd.Timestamp(f"{DAY} 20:00", tz=NY))
        self.assertIn("big_prints_source", merged.columns)
        self.assertTrue(merged["big_prints_source"].isna().all())
        self.assertIn("skipped", info["notice"])


def minute_bars(volumes: dict[str, int], base: int = 1000, open_price=10.0, closes: dict | None = None):
    """A full 9:30-15:59 session of minute bars with `base` volume, except the
    given 'HH:MM' minutes."""
    index = pd.date_range(f"{DAY} 09:30", f"{DAY} 15:59", freq="1min", tz=NY)
    frame = pd.DataFrame({"Open": open_price, "Close": open_price, "Volume": base}, index=index)
    for minute, volume in volumes.items():
        frame.loc[pd.Timestamp(f"{DAY} {minute}", tz=NY), "Volume"] = volume
    for minute, close in (closes or {}).items():
        frame.loc[pd.Timestamp(f"{DAY} {minute}", tz=NY), "Close"] = close
    return frame


def minute_fields():
    return summarize_minute_spikes(minute_bars({"11:00": 50_000}, closes={"11:00": 10.5}), 10)


class MinuteSpikes(unittest.TestCase):
    def test_flags_minutes_at_the_multiple(self):
        bars = minute_bars({"11:00": 10_000, "12:00": 9_999, "13:00": 30_000},
                           closes={"11:00": 10.2, "13:00": 9.8})
        s = summarize_minute_spikes(bars, 10)
        self.assertEqual(s["big_prints_count"], 2)                   # 10x counts, 9.999x doesn't
        self.assertEqual(s["big_prints_source"], SOURCE_MINUTE)
        top = s[DETAIL_FIELD]["top"]
        self.assertEqual([x["time"] for x in top], ["13:00", "11:00"])
        self.assertEqual([x["direction"] for x in top], ["down", "up"])
        self.assertEqual(top[0]["multiple"], 30.0)
        self.assertAlmostEqual(top[0]["dollars"], 30_000 * 9.8)
        self.assertEqual(s["big_prints_buy_dollars"], round(10_000 * 10.2))
        self.assertEqual(s["big_prints_sell_dollars"], round(30_000 * 9.8))

    def test_open_and_close_minutes_are_labelled(self):
        bars = minute_bars({"09:30": 50_000, "09:34": 50_000, "09:35": 50_000,
                            "15:49": 50_000, "15:50": 50_000, "15:59": 50_000})
        windows = {x["time"]: x["window"] for x in summarize_minute_spikes(bars, 10, top=10)[DETAIL_FIELD]["top"]}
        self.assertEqual(windows, {"09:30": "open", "09:34": "open", "09:35": "",
                                   "15:49": "", "15:50": "close", "15:59": "close"})

    def test_flat_minute(self):
        s = summarize_minute_spikes(minute_bars({"11:00": 50_000}), 10)
        self.assertEqual(s[DETAIL_FIELD]["top"][0]["direction"], "flat")
        self.assertEqual(s[DETAIL_FIELD]["mostly"], "mixed")

    def test_suspect_minutes_are_dropped(self):
        # 390 minutes x 1,000 = 390,000 + spikes. A 200,000 minute is over 10% of the day.
        bars = minute_bars({"11:00": 200_000, "12:00": 20_000})
        daily = bars["Volume"].sum()
        s = summarize_minute_spikes(bars, 10, daily_volume=daily)
        self.assertEqual([x["time"] for x in s[DETAIL_FIELD]["top"]], ["12:00"])
        self.assertEqual(s[DETAIL_FIELD]["suspect_minutes"], 1)

    def test_no_bars(self):
        self.assertIsNone(summarize_minute_spikes(pd.DataFrame(columns=["Open", "Close", "Volume"]), 10))

    def test_quiet_session_has_no_spikes(self):
        s = summarize_minute_spikes(minute_bars({}), 10)
        self.assertEqual(s["big_prints_count"], 0)


class SessionWindow(unittest.TestCase):
    def test_after_the_close_runs_just_past_four(self):
        start, end, still_open = session_window(DAY, pd.Timestamp(f"{DAY} 20:00", tz=NY))
        self.assertEqual(start, pd.Timestamp(f"{DAY} 09:30", tz=NY))
        self.assertEqual(end, pd.Timestamp(f"{DAY} 16:02", tz=NY))
        self.assertFalse(still_open)

    def test_during_the_session_stops_sixteen_minutes_ago(self):
        _, end, still_open = session_window(DAY, pd.Timestamp(f"{DAY} 13:00", tz=NY))
        self.assertEqual(end, pd.Timestamp(f"{DAY} 12:44", tz=NY))
        self.assertTrue(still_open)

    def test_too_early_is_none(self):
        self.assertIsNone(session_window(DAY, pd.Timestamp(f"{DAY} 09:40", tz=NY)))

    def test_weekend_run_uses_the_last_session(self):
        # The session date comes from the latest daily bar (Friday), and a
        # Sunday "now" is long after it.
        friday = dt.date(2026, 11, 13)
        start, end, still_open = session_window(friday, pd.Timestamp("2026-11-15 12:00", tz=NY))
        self.assertEqual(start.date(), friday)
        self.assertFalse(still_open)

    def test_session_date_comes_from_the_results(self):
        results = results_frame()
        results.attrs["session_date"] = dt.date(2026, 11, 13)
        self.assertEqual(whales._session_date(results), dt.date(2026, 11, 13))


def results_frame() -> pd.DataFrame:
    """Synthetic results for DAY. The session date is set the way run_screen
    sets it, so nothing looks it up online or depends on today's date."""
    frame = pd.DataFrame({
        "ticker": ["AAA", "BBB", "CCC"],
        "signal": ["STRONG_SHORT", "WATCH_LONG", "NEUTRAL"],
        "trigger": ["NONE", "NONE", "NONE"],
        "side": ["SHORT", "LONG", ""],
        "score": [4, 3, 0],
        "close": [10.0, 20.0, 30.0],
        "pct_change_1d": [1.0, 1.0, 1.0],
        "rsi": [75.0, 25.0, 50.0],
        "percent_b": [1.1, -0.1, 0.5],
        "trend": ["Uptrend"] * 3,
        "volume_ratio": [1.2, 1.2, 1.2],
        "vol_signal": ["SELLING", "BUYING", "NONE"],
        "vp_node": ["POC", "HVN", "NONE"],
        "vp_node_price": [10.0, 20.0, None],
        "poc": [10.0, 20.0, 30.0],
        "poc_dist_pct": [0.1, 0.1, 0.1],
    })
    frame.attrs["session_date"] = DAY
    return frame


class Targets(unittest.TestCase):
    def test_candidates_then_flow_tickers(self):
        self.assertEqual(flow_targets(results_frame(), 3, ["PLTR", "AAA"]), ["AAA", "BBB", "PLTR"])
        self.assertEqual(flow_targets(results_frame(), 4, []), ["AAA"])

    def test_parse_flow_tickers(self):
        self.assertEqual(parse_flow_tickers(" pltr, AAPL,,pltr "), ["PLTR", "AAPL"])
        self.assertEqual(parse_flow_tickers(None), [])

    def test_console_summary(self):
        info = {"source": SOURCE_ALPACA, "min_dollars": MILLION, "spike_mult": 10, "notice": None,
                "fields": {"AAA": {"big_prints_count": 4}, "BBB": {"big_prints_count": 0}}}
        self.assertEqual(console_summary(info),
                         "Whales Scan: 1 tickers with prints >= $1,000,000, 2 checked (source: Alpaca SIP)")
        info["source"] = SOURCE_MINUTE
        self.assertIn("1-minute volume spikes >= 10x", console_summary(info))


# ---------------------------------------------------------------- dashboard

def alpaca_fields():
    return summarize_trades([
        trade(0, 10.0, 100),
        trade(1, 10.1, 400_000),                                  # $4.04M likely buy
        trade(2, 10.1, 300_000),                                  # $3.03M likely buy
        trade(3, 10.0, 200_000),                                  # $2.0M likely sell
        trade(4, 10.05, 100_000, codes=("@", "6", "X")),          # closing auction
    ], MILLION)


def dashboard_frame() -> pd.DataFrame:
    return merge_whales(results_frame(), {"AAA": alpaca_fields(), "BBB": minute_fields()})


def render(df, whales_info=None, min_score=0):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dash.html"
        write_html_dashboard(df, str(path), universe_label="Test", min_price=5.0, rsi_period=14,
                             rsi_overbought=70, rsi_oversold=30, bb_period=20, bb_std=2.0,
                             min_score=min_score, whales=whales_info)
        return path.read_text(encoding="utf-8")


def table_html(page, table_id):
    return page.split(f'<table id="{table_id}"')[1].split("</table>\n</div>")[0]


INFO = {"source": SOURCE_ALPACA, "session_label": "Nov 17 session", "min_dollars": MILLION,
        "spike_mult": 10, "flow_tickers": ["PLTR", "AAA"], "notice": None,
        "fields": {"PLTR": alpaca_fields(), "AAA": alpaca_fields()}}


class Dashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = render(dashboard_frame(), INFO)
        cls.short = table_html(cls.page, "short-table")

    def test_column_sits_after_profile_when_there_are_no_earnings(self):
        header = re.search(r"<thead>.*?</thead>", self.short, re.S).group(0)
        labels = re.findall(r"<th[^>]*>([^<]+)</th>", header)
        self.assertEqual(labels[-3:], ["Profile", "Whales Scan", "Trigger"])

    def test_column_sits_after_earnings(self):
        df = dashboard_frame()
        for field in ALL_FIELDS:
            df[field] = None
        labels = re.findall(r"<th[^>]*>([^<]+)</th>",
                            re.search(r"<thead>.*?</thead>", table_html(render(df, INFO), "short-table"), re.S).group(0))
        self.assertEqual(labels[-4:], ["Profile", "Earnings", "Whales Scan", "Trigger"])

    def test_alpaca_cell_summary_and_colours(self):
        cell = re.search(r'<td class="whales-cell"[^>]*>(.*?)</td>', self.short, re.S).group(1)
        self.assertIn('3 prints · $9.1M · <span class="flow-buy"><span aria-hidden="true">▲</span> '
                      'mostly buy (est.)</span>', cell)
        self.assertIn('class="whale-toggle" aria-expanded="false" aria-controls="short-table-whales-1">'
                      "View whales scan</button>", cell)

    def test_minute_cell_summary(self):
        cell = re.search(r'<td class="whales-cell"[^>]*>(.*?)</td>', table_html(self.page, "long-table"), re.S).group(1)
        self.assertIn('1 spike · ~$525K · <span class="flow-buy"><span aria-hidden="true">▲</span> up</span>', cell)

    def test_dash_when_nothing_qualifies(self):
        quiet = merge_whales(results_frame(), {"AAA": summarize_trades([trade(0, 10.0, 100)], MILLION)})
        cell = re.search(r'<td class="whales-cell"[^>]*>(.*?)</td>', table_html(render(quiet, INFO), "short-table"), re.S).group(1)
        self.assertEqual(cell, '<span class="muted">—</span>')

    def test_detail_row_has_top_prints_auctions_and_estimate_labels(self):
        detail = re.search(r'<tr class="whale-detail[^"]*" id="short-table-whales-1" data-detail-for="AAA" hidden>'
                           r".*?</div></td>\s*</tr>", self.short, re.S).group(0)
        self.assertIn("<caption>Largest 3 prints</caption>", detail)
        self.assertIn("Side (est.)", detail)
        self.assertIn('<span class="flow-sell"><span aria-hidden="true">▼</span> likely sell</span>', detail)
        self.assertIn("Auction prints (listed, not counted above)", detail)
        self.assertIn("closing auction", detail)
        self.assertIn("tick-rule estimate", detail)

    def test_colspan_matches_the_header(self):
        header = re.search(r"<thead>.*?</thead>", self.short, re.S).group(0)
        columns = len(re.findall(r"<th[ >]", header))
        self.assertEqual(re.findall(r'<tr class="whale-detail[^>]*>\s*<td colspan="(\d+)"', self.short),
                         [str(columns)])

    def test_category_panel_has_the_column_and_unique_ids(self):
        category = table_html(self.page, "category-table")
        self.assertIn(">Whales Scan</th>", category)
        self.assertIn('id="category-table-whales-1"', category)
        ids = re.findall(r'\sid="([^"]+)"', self.page)
        self.assertEqual([i for i, n in Counter(ids).items() if n > 1], [])

    def test_flow_watchlist_lists_every_flow_ticker(self):
        flow = table_html(self.page, "flow-table")
        self.assertEqual(re.findall(r'<tr data-ticker="([^"]+)"', flow), ["PLTR", "AAA"])
        self.assertIn("Not in this scan", flow)
        self.assertIn("Short table", flow)
        self.assertIn('id="flow-table-whales-1"', flow)

    def test_footer_names_the_source_and_caveats(self):
        footer = self.page.split("<footer>")[1]
        for expected in ("Alpaca's SIP feed", "Buy/sell is an estimate", "split orders into many small pieces"):
            self.assertIn(expected, footer)
        minute_page = render(dashboard_frame(), {**INFO, "source": SOURCE_MINUTE, "flow_tickers": []})
        self.assertIn("volume spikes, not individual trades", minute_page.split("<footer>")[1])

    def test_script_moves_every_detail_row_with_its_stock(self):
        script = self.page.split("<script>")[1]
        self.assertIn("details.get(ticker).push(row)", script)
        self.assertIn("'whale-toggle': ['View whales scan', 'Hide whales scan']", script)

    def test_no_flow_leaves_the_dashboard_as_it_was(self):
        page = render(results_frame())
        self.assertNotIn(">Whales Scan</th>", page)
        self.assertNotIn("flow-table", page)


class Csv(unittest.TestCase):
    def test_csv_gets_the_big_prints_columns_but_not_the_details(self):
        df = dashboard_frame()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.csv"
            write_csv(df, str(path))
            csv = pd.read_csv(path)
        self.assertEqual(csv.columns.tolist(), results_frame().columns.tolist() + WHALE_FIELDS)
        self.assertNotIn(DETAIL_FIELD, csv.columns)
        self.assertEqual(csv.loc[0, "big_prints_count"], 3)
        self.assertEqual(csv.loc[0, "big_prints_source"], SOURCE_ALPACA)
        self.assertEqual(csv.loc[1, "big_prints_source"], SOURCE_MINUTE)
        self.assertTrue(np.isnan(csv.loc[2, "big_prints_count"]))


if __name__ == "__main__":
    unittest.main()
