"""
test_report.py
--------------
Tests for the dashboard's clickable summary cards and their category panel,
rendered from synthetic results. Nothing here touches the network.

Run with:  python -m unittest test_report -v
"""

from __future__ import annotations
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
import pandas as pd

from earnings import ALL_FIELDS, HISTORY_FIELD, merge_earnings
from report import CARD_CATEGORIES, write_html_dashboard

# One row per ticker: (signal, trigger, side, score, rsi). Chosen so that
# every category has something except strong_long, which stays empty, and so
# AAA sits in four categories at once.
CASES = {
    "AAA": ("STRONG_SHORT", "SHORT_TRIGGER", "SHORT", 4, 78.0),  # full, triggers, strong_short, all
    "BBB": ("WATCH_LONG", "LONG_TRIGGER", "LONG", 4, 31.0),      # full, triggers, watch, all
    "CCC": ("WATCH_SHORT", "NONE", "SHORT", 2, 72.0),            # watch, all
    "DDD": ("NEUTRAL", "LONG_TRIGGER", "LONG", 1, 45.0),         # triggers, all
    "EEE": ("NEUTRAL", "NONE", "", 0, None),                     # all (no RSI)
    "FFF": ("NEUTRAL", "REENTRY_LOW_VOLUME", "", 0, 60.0),       # all (low volume isn't a trigger)
    "GGG": ("WATCH_SHORT", "NONE", "SHORT", 2, 90.0),            # watch, all
}

EXPECTED = {
    "full_confluence": {"AAA", "BBB"},
    "triggers": {"AAA", "BBB", "DDD"},
    "strong_short": {"AAA"},
    "strong_long": set(),
    "watch": {"BBB", "CCC", "GGG"},
    "all": set(CASES),
}


def results_frame() -> pd.DataFrame:
    tickers = list(CASES)
    return pd.DataFrame(
        {
            "ticker": tickers,
            "signal": [CASES[t][0] for t in tickers],
            "trigger": [CASES[t][1] for t in tickers],
            "side": [CASES[t][2] for t in tickers],
            "score": [CASES[t][3] for t in tickers],
            "close": [10.0] * len(tickers),
            "pct_change_1d": [1.0] * len(tickers),
            "rsi": [CASES[t][4] for t in tickers],
            "percent_b": [0.5] * len(tickers),
            "trend": ["Uptrend"] * len(tickers),
            "pct_from_sma_50": [1.0] * len(tickers),
            "volume_ratio": [1.2] * len(tickers),
            "vol_signal": ["NONE"] * len(tickers),
            "vp_node": ["NONE"] * len(tickers),
            "vp_node_price": [None] * len(tickers),
            "poc": [10.0] * len(tickers),
            "poc_dist_pct": [0.1] * len(tickers),
        }
    )


def earnings_fields() -> dict:
    """Earnings for AAA and BBB only, the way the real run only fetches them
    for candidates, so both have a detail row and the rest have none."""
    fields = dict.fromkeys(ALL_FIELDS)
    fields.update(
        earnings_status="JUST_REPORTED", last_earnings_date="2026-10-30",
        last_eps_estimate=1.0, last_eps_actual=1.2, last_surprise_pct=20.0,
        last_result="Beat", days_since_last=4,
    )
    fields[HISTORY_FIELD] = [{"date": "2026-10-30", "timing": "after close", "eps_estimate": 1.0,
                              "eps_actual": 1.2, "surprise_pct": 20.0, "result": "Beat"}]
    return {"AAA": dict(fields), "BBB": dict(fields)}


def render(df: pd.DataFrame, min_score: int = 3) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dash.html"
        write_html_dashboard(
            df, str(path), universe_label="Test", min_price=5.0, rsi_period=14,
            rsi_overbought=70, rsi_oversold=30, bb_period=20, bb_std=2.0, min_score=min_score,
        )
        return path.read_text(encoding="utf-8")


def table_html(page: str, table_id: str) -> str:
    return page.split(f'<table id="{table_id}"')[1].split("</table>\n</div>")[0]


def cards(page: str) -> dict[str, dict]:
    """{category: {"num", "label", "button"}} from the summary cards."""
    found = {}
    for button in re.findall(r'<button type="button" class="stat[^"]*" data-cat=.*?</button>', page, re.S):
        key = re.search(r'data-cat="([^"]+)"', button).group(1)
        found[key] = {
            "num": int(re.search(r'<span class="num">(\d+)</span>', button).group(1)),
            "label": re.search(r'<span class="lbl">(.*?)</span>', button, re.S).group(1),
            "button": button,
        }
    return found


def category_rows(page: str) -> dict[str, list[str]]:
    """{ticker: its data-cats list} for the stock rows in the category panel."""
    table = table_html(page, "category-table")
    return {
        ticker: cats.split()
        for ticker, cats in re.findall(r'<tr [^>]*data-ticker="([^"]+)" data-cats="([^"]*)"', table)
    }


class Cards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = render(merge_earnings(results_frame(), earnings_fields()))
        cls.cards = cards(cls.page)
        cls.rows = category_rows(cls.page)

    def test_six_cards_one_per_category(self):
        self.assertEqual(list(self.cards), list(CARD_CATEGORIES))

    def test_each_card_number_equals_its_rows(self):
        tagged = Counter(cat for cats in self.rows.values() for cat in cats)
        for key, expected in EXPECTED.items():
            with self.subTest(key):
                self.assertEqual(self.cards[key]["num"], len(expected))
                self.assertEqual(tagged[key], len(expected))
                self.assertEqual({t for t, cats in self.rows.items() if key in cats}, expected)

    def test_a_stock_can_be_in_several_categories(self):
        self.assertEqual(self.rows["AAA"], ["full_confluence", "triggers", "strong_short", "all"])

    def test_every_ticker_is_rendered_once_in_the_panel(self):
        table = table_html(self.page, "category-table")
        self.assertEqual(sorted(re.findall(r'data-ticker="([^"]+)"', table)), sorted(CASES))
        self.assertEqual(len(re.findall(r'data-cats="', self.page)), len(CASES))

    def test_card_labels_keep_their_text_and_breakdowns(self):
        labels = {key: card["label"] for key, card in self.cards.items()}
        self.assertEqual(labels["full_confluence"], "Full-confluence setups, 4/4 (1 short / 1 long)")
        self.assertEqual(labels["triggers"], "Confirmed re-entry triggers today (1 short / 2 long)")
        self.assertEqual(labels["strong_short"], "Strong short signals (RSI &ge; 70 and price at/above upper band)")
        self.assertEqual(labels["strong_long"], "Strong long signals (RSI &le; 30 and price at/below lower band)")
        self.assertEqual(labels["watch"], "On watch — only one condition triggered")
        self.assertEqual(labels["all"], "Total tickers with usable data")

    def test_cards_are_accessible_buttons(self):
        for key, card in self.cards.items():
            with self.subTest(key):
                self.assertIn('aria-pressed="false"', card["button"])
                self.assertIn('aria-controls="category-panel"', card["button"])
                self.assertIn('<span class="hint">Click to view</span>', card["button"])
        self.assertIn('data-title="Confirmed re-entry triggers"', self.cards["triggers"]["button"])

    def test_empty_category_is_still_a_card(self):
        self.assertEqual(self.cards["strong_long"]["num"], 0)
        self.assertIn('<p class="empty-note category-empty" hidden>No stocks in this category today.</p>',
                      self.page)

    def test_panel_starts_hidden_with_every_row_off(self):
        self.assertRegex(self.page, r'<section class="panel category-panel" id="category-panel"[^>]* hidden>')
        table = table_html(self.page, "category-table")
        for row in re.findall(r"<tr [^>]*data-(?:ticker|detail-for)=[^>]*>", table):
            self.assertIn("off-cat", row)

    def test_panel_sorted_by_score_then_most_stretched_rsi(self):
        # Scores 4, 4, 2, 2, 1, 0, 0. Ties go to the RSI furthest from 50; EEE
        # has no RSI, so it goes last among the zeros.
        self.assertEqual(list(self.rows), ["AAA", "BBB", "GGG", "CCC", "DDD", "FFF", "EEE"])
        orders = re.findall(r'data-order="(\d+)"', table_html(self.page, "category-table"))
        self.assertEqual(orders, [str(i) for i in range(1, len(CASES) + 1)])

    def test_panel_has_a_side_column(self):
        table = table_html(self.page, "category-table")
        header = re.findall(r"<th[^>]*>([^<]+)</th>", re.search(r"<thead>.*?</thead>", table, re.S).group(0))
        self.assertEqual(header[:3], ["Ticker", "Side", "Score"])
        self.assertIn("Earnings", header)
        side = lambda t: re.search(rf'data-ticker="{t}".*?</td>\s*<td data-sort="[^"]*">(.*?)</td>',
                                   table, re.S).group(1)
        self.assertIn(">Short</span>", side("AAA"))
        self.assertIn(">Long</span>", side("BBB"))
        self.assertIn(">—</span>", side("EEE"))

    def test_earnings_details_work_in_the_panel_with_their_own_ids(self):
        table = table_html(self.page, "category-table")
        self.assertEqual(table.count('class="earn-toggle"'), 2)
        self.assertIn('aria-controls="category-table-earnings-1"', table)
        self.assertRegex(table, r'id="category-table-earnings-1" data-detail-for="AAA" hidden>')
        header = re.search(r"<thead>.*?</thead>", table, re.S).group(0)
        columns = len(re.findall(r"<th[ >]", header))
        self.assertEqual(columns, 14)
        self.assertEqual(re.findall(r'<tr class="earn-detail[^>]*>\s*<td colspan="(\d+)"', table),
                         [str(columns)] * 2)

    def test_every_id_on_the_page_is_unique(self):
        ids = re.findall(r'\sid="([^"]+)"', self.page)
        duplicates = [i for i, n in Counter(ids).items() if n > 1]
        self.assertEqual(duplicates, [])
        # AAA has an earnings panel in both the Short table and the category panel.
        self.assertIn("short-table-earnings-1", ids)
        self.assertIn("category-table-earnings-1", ids)

    def test_short_and_long_tables_still_follow_min_score(self):
        short = re.findall(r'data-ticker="([^"]+)"', table_html(self.page, "short-table"))
        long = re.findall(r'data-ticker="([^"]+)"', table_html(self.page, "long-table"))
        self.assertEqual(short, ["AAA"])
        self.assertEqual(long, ["BBB"])
        self.assertNotIn("data-cats", table_html(self.page, "short-table"))
        self.assertNotIn(">Side</th>", table_html(self.page, "short-table"))

    def test_script_drives_the_panel(self):
        script = self.page.split("<script>")[1]
        for expected in ("document.querySelectorAll('button.stat[data-cat]')",
                         ".split(' ').includes(key)",
                         "row.classList.toggle('off-cat', !inCategory)",
                         "if (detail) detail.classList.toggle('off-cat', !inCategory)",
                         "button.category-close"):
            self.assertIn(expected, script)


class CardsWithoutEarnings(unittest.TestCase):
    def test_no_earnings_column_in_the_panel_either(self):
        page = render(results_frame(), min_score=0)
        table = table_html(page, "category-table")
        self.assertNotIn(">Earnings</th>", table)
        self.assertEqual(cards(page)["all"]["num"], len(CASES))

    def test_empty_results_render_with_zero_cards(self):
        page = render(results_frame().iloc[0:0])
        self.assertEqual({key: card["num"] for key, card in cards(page).items()},
                         dict.fromkeys(CARD_CATEGORIES, 0))


if __name__ == "__main__":
    unittest.main()
