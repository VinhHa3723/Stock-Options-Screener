"""
report.py
---------
Turns the screener's results DataFrame into:
  1. A CSV export (everything, full precision, for your own spreadsheet work)
  2. A self-contained HTML dashboard (sortable/filterable tables, no
     external dependencies, works by double-clicking the file)
"""

from __future__ import annotations
import datetime as dt
import html as html_lib
from pathlib import Path
import pandas as pd
from jinja2 import Environment, BaseLoader

from earnings import HISTORY_FIELD, HISTORY_QUARTERS, short_date
from whales import (
    CLOSE_MINUTES,
    DETAIL_FIELD,
    OPEN_MINUTES,
    SOURCE_ALPACA,
    SOURCE_MINUTE,
    SUSPECT_SHARE_OF_DAY,
)

SIGNAL_LABELS = {
    "STRONG_SHORT": "Strong short (overbought)",
    "WATCH_SHORT": "Watch — leaning short",
    "STRONG_LONG": "Strong long (oversold)",
    "WATCH_LONG": "Watch — leaning long",
    "NEUTRAL": "Neutral",
    "NO_DATA": "Insufficient data",
}

TRIGGER_LABELS = {
    "SHORT_TRIGGER": "Short trigger",
    "LONG_TRIGGER": "Long trigger",
    "REENTRY_LOW_VOLUME": "Re-entry, low volume",
    "NONE": "—",
}

TRIGGER_CSS_CLASS = {
    "SHORT_TRIGGER": "trig-short",
    "LONG_TRIGGER": "trig-long",
    "REENTRY_LOW_VOLUME": "trig-low-volume",
    "NONE": "trig-none",
}

# Earnings result -> (CSS class suffix, symbol). The symbol and the word carry
# the meaning too, so colour is never the only cue.
EARNINGS_RESULT_STYLES = {
    "Beat": ("beat", "▲"),
    "Miss": ("miss", "▼"),
    "In line": ("inline", "●"),
    "No estimate": ("none", ""),
}

# (header, sorts numerically). The earnings detail row and the empty-table
# note span len() of this, so their colspan always matches the header.
TABLE_COLUMNS = [
    ("Ticker", False),
    ("Score", True),
    ("Close", True),
    ("1D %", True),
    ("RSI", True),
    ("%B", True),
    ("Trend", False),
    ("Signal", False),
    ("Volume", False),
    ("Profile", False),
    ("Earnings", True),
    ("Whales Scan", True),
    ("Trigger", False),
]


def _table_columns(
    show_earnings: bool, show_side: bool = False, show_whales: bool = False
) -> list[tuple[str, bool]]:
    columns = [
        c for c in TABLE_COLUMNS
        if (show_earnings or c[0] != "Earnings") and (show_whales or c[0] != "Whales Scan")
    ]
    if show_side:
        # The category panel can mix both sides, so it says which each row is.
        columns.insert(1, ("Side", False))
    return columns


# The summary cards' categories: key -> (panel title, rule picking its rows
# from the results). A card's number and the rows its panel lists both come
# from the same rule, so they always agree.
CARD_CATEGORIES = {
    "full_confluence": (
        "Full-confluence setups (4/4)",
        lambda df: df["side"].isin(["SHORT", "LONG"]) & (df["score"] == 4),
    ),
    "triggers": (
        "Confirmed re-entry triggers",
        lambda df: df["trigger"].isin(["SHORT_TRIGGER", "LONG_TRIGGER"]),
    ),
    "strong_short": ("Strong short signals", lambda df: df["signal"] == "STRONG_SHORT"),
    "strong_long": ("Strong long signals", lambda df: df["signal"] == "STRONG_LONG"),
    "watch": ("On watch", lambda df: df["signal"].isin(["WATCH_SHORT", "WATCH_LONG"])),
    "all": ("All tickers with usable data", lambda df: pd.Series(True, index=df.index)),
}


def write_csv(df: pd.DataFrame, output_path: str) -> str:
    # The quarter history and the Whales Scan details are per-ticker lists and
    # dicts for the dashboard, not columns.
    df.drop(columns=[HISTORY_FIELD, DETAIL_FIELD], errors="ignore").to_csv(output_path, index=False)
    return output_path


def _chart_url(ticker: str) -> str:
    """Link to the stockanalysis.com interactive chart for a ticker.
    Our tickers use a dash for share classes (BRK-B, the yfinance style);
    stockanalysis.com uses a dot (BRK.B)."""
    return f"https://stockanalysis.com/chart/{str(ticker).upper().replace('-', '.')}/"


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value))


def _fmt_ratio(value) -> str:
    return "—" if _is_missing(value) else f"{value:.1f}×"


def _fmt_price(value) -> str:
    return "—" if _is_missing(value) else f"${value:,.2f}"


def _fmt_signed_pct(value) -> str:
    """Format a percent value with an explicit + sign for positive numbers,
    e.g. 6.55 -> '+6.55%', -3.2 -> '-3.20%', None -> '—'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.2f}%"


def _fmt_eps(value) -> str:
    return "—" if _is_missing(value) else f"{value:.2f}"


def _fmt_revenue(value, currency=None) -> str:
    """Revenue in the company's reporting currency, e.g. '$4.11B' or
    'EUR 11.66B' (some ADRs report in EUR or CNY). No symbol if it's unknown."""
    if _is_missing(value):
        return "—"
    size = abs(value)
    for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if size >= threshold:
            amount = f"{value / threshold:.2f}{suffix}"
            break
    else:
        amount = f"{value:,.0f}"
    if _is_missing(currency):
        return amount
    return f"${amount}" if currency == "USD" else f"{currency} {amount}"


def _short_iso_date(value: str) -> str:
    return short_date(dt.date.fromisoformat(value))


def _long_iso_date(value: str) -> str:
    """'Oct 30, 2026'"""
    day = dt.date.fromisoformat(value)
    return f"{short_date(day)}, {day.year}"


def _result_key(result) -> str:
    return EARNINGS_RESULT_STYLES.get(result, ("none", ""))[0]


def _result_html(result, surprise=None) -> str:
    """'▲ Beat +11.8%', or just '▲ Beat' without a surprise. The symbol is
    hidden from screen readers, since the word already says it."""
    symbol = EARNINGS_RESULT_STYLES.get(result, ("none", ""))[1]
    label = html_lib.escape(str(result))
    if result != "No estimate" and not _is_missing(surprise):
        label += f" {surprise:+.1f}%"
    return f'<span aria-hidden="true">{symbol}</span> {label}' if symbol else label


def _reported_line(r: dict) -> str:
    """'Reported Oct 30 (4d ago) · EPS 1.23 vs 1.10 · ▲ Beat +11.8%'"""
    days = r["days_since_last"]
    when = "today" if days == 0 else f"{_short_iso_date(r['last_earnings_date'])} ({days}d ago)"
    eps = f"EPS {_fmt_eps(r['last_eps_actual'])}"
    if not _is_missing(r["last_eps_estimate"]):
        eps += f" vs {_fmt_eps(r['last_eps_estimate'])}"

    result = r["last_result"]
    tag = _result_html(result, r["last_surprise_pct"])
    return f'Reported {when} · {eps} · <span class="tag earn-{_result_key(result)}">{tag}</span>'


def _next_date_text(r: dict) -> str:
    """'Nov 12' or 'today', or the window ('Nov 12-17 est.') if it's estimated."""
    timing = r["next_earnings_timing"] or ""
    if timing.endswith("est."):
        return timing
    return "today" if r["days_until_next"] == 0 else _short_iso_date(r["next_earnings_date"])


def _upcoming_line(r: dict) -> str:
    """'Earnings Nov 12, after close (in 9d)'"""
    days = r["days_until_next"]
    text = f"Earnings {_next_date_text(r)}"
    if r["next_earnings_timing"] in ("before open", "after close"):
        text += f", {r['next_earnings_timing']}"
    if days > 0:
        text += f" (in {days}d)"
    return f'<span class="tag earn-soon">{html_lib.escape(text)}</span>'


def _fmt_earnings_cell(r: dict) -> str:
    """The Earnings cell's HTML: what just happened and/or what's coming up,
    otherwise a quiet note of the next date."""
    status = r.get("earnings_status")
    if _is_missing(status):
        return '<span class="muted">—</span>'

    lines = []
    if "JUST_REPORTED" in status:
        lines.append(_reported_line(r))
    if "UPCOMING" in status:
        lines.append(_upcoming_line(r))
    if lines:
        return "<br>".join(lines)

    if not _is_missing(r.get("days_until_next")):
        text = f"Next {_next_date_text(r)} ({r['days_until_next']}d)"
    elif not _is_missing(r.get("days_since_last")):
        text = f"Last {_short_iso_date(r['last_earnings_date'])} ({r['days_since_last']}d ago)"
    else:
        text = "—"
    return f'<span class="muted">{html_lib.escape(text)}</span>'


def _earnings_tooltip(r: dict) -> str:
    """Every earnings detail as plain text, one fact per line."""
    if _is_missing(r.get("earnings_status")):
        return "No earnings data from Yahoo"
    lines = []

    if not _is_missing(r.get("last_earnings_date")):
        lines.append(
            f"Last report: {r['last_earnings_date']} ({r['days_since_last']}d ago)\n"
            f"EPS {_fmt_eps(r['last_eps_actual'])} vs estimate {_fmt_eps(r['last_eps_estimate'])}, "
            f"surprise {_fmt_signed_pct(r['last_surprise_pct'])}, {r['last_result']}"
        )

    if not _is_missing(r.get("last_revenue")):
        revenue = _fmt_revenue(r["last_revenue"], r.get("revenue_currency"))
        yoy = r.get("last_revenue_yoy_pct")
        yoy_text = "" if _is_missing(yoy) else f", {_fmt_signed_pct(yoy)} YoY"
        line = f"Revenue {revenue}{yoy_text}, quarter ended {r['last_revenue_period_end']}"
        if r.get("last_revenue_current") is False:
            line += " (older than the last report; Yahoo hasn't updated yet)"
        lines.append(line)

    if not _is_missing(r.get("next_earnings_date")):
        estimates = f"EPS estimate {_fmt_eps(r['next_eps_estimate'])}"
        if not _is_missing(r.get("next_revenue_estimate")):
            estimates += (
                f", revenue estimate "
                f"{_fmt_revenue(r['next_revenue_estimate'], r.get('revenue_currency'))}"
            )
        lines.append(
            f"Next report: {r['next_earnings_date']}, {r['next_earnings_timing']} "
            f"(in {r['days_until_next']}d)\n{estimates}"
        )

    lines.append(f"Status: {r['earnings_status']}")
    return "\n".join(lines)


def _has_earnings(r: dict) -> bool:
    return not _is_missing(r.get("earnings_status"))


def _history(r: dict) -> list[dict]:
    history = r.get(HISTORY_FIELD)
    return history if isinstance(history, list) else []


def _days_text(days: int, future: bool) -> str:
    """'today', 'in 9 days', '1 day ago'."""
    if days == 0:
        return "today"
    unit = "day" if days == 1 else "days"
    return f"in {days} {unit}" if future else f"{days} {unit} ago"


def _detail_list(items: list[tuple[str, str]]) -> str:
    """(label, value HTML) pairs as a definition list."""
    return "<dl>" + "".join(f"<dt>{label}</dt><dd>{value}</dd>" for label, value in items) + "</dl>"


def _revenue_text(r: dict) -> str:
    """'$14.57B, +12.85% YoY, quarter ended Sep 30, 2026', as in the tooltip."""
    text = _fmt_revenue(r["last_revenue"], r.get("revenue_currency"))
    yoy = r.get("last_revenue_yoy_pct")
    if not _is_missing(yoy):
        text += f", {_fmt_signed_pct(yoy)} YoY"
    if not _is_missing(r.get("last_revenue_period_end")):
        text += f", quarter ended {_long_iso_date(r['last_revenue_period_end'])}"
    if r.get("last_revenue_current") is False:
        text += " (older than the last report; Yahoo hasn't updated yet)"
    return html_lib.escape(text)


def _panel_last_report(r: dict) -> str:
    items = []
    if not _is_missing(r.get("last_earnings_date")):
        key = _result_key(r["last_result"])
        when = [_long_iso_date(r["last_earnings_date"])]
        history = _history(r)
        if history and history[0]["date"] == r["last_earnings_date"]:
            when.append(history[0]["timing"])
        when.append(_days_text(r["days_since_last"], future=False))
        items += [
            ("Date", html_lib.escape(" · ".join(when))),
            ("EPS", f'<span class="mono">{_fmt_eps(r["last_eps_actual"])}</span> reported vs '
                    f'<span class="mono">{_fmt_eps(r["last_eps_estimate"])}</span> estimate'),
            ("Surprise", f'<span class="mono res-{key}">{_fmt_signed_pct(r["last_surprise_pct"])}</span>'),
            ("Result", f'<span class="res-{key}">{_result_html(r["last_result"])}</span>'),
        ]
    if not _is_missing(r.get("last_revenue")):
        items.append(("Revenue", _revenue_text(r)))
    body = _detail_list(items) if items else '<p class="muted">No reported quarter from Yahoo.</p>'
    return f"<section><h3>Last report</h3>{body}</section>"


def _panel_next_report(r: dict) -> str:
    if _is_missing(r.get("next_earnings_date")):
        body = '<p class="muted">No upcoming date from Yahoo.</p>'
        return f"<section><h3>Next report</h3>{body}</section>"

    timing = r["next_earnings_timing"] or ""
    days = r["days_until_next"]
    if timing.endswith("est."):
        # An estimated window, e.g. 'Nov 12-17 est.', which can already be open.
        when = [timing, "window already open" if days == 0 else _days_text(days, future=True)]
    else:
        when = [_long_iso_date(r["next_earnings_date"]), timing, _days_text(days, future=True)]
    items = [
        ("Date", html_lib.escape(" · ".join(w for w in when if w))),
        ("EPS estimate", f'<span class="mono">{_fmt_eps(r["next_eps_estimate"])}</span>'),
    ]
    if not _is_missing(r.get("next_revenue_estimate")):
        revenue = _fmt_revenue(r["next_revenue_estimate"], r.get("revenue_currency"))
        items.append(("Revenue estimate", html_lib.escape(revenue)))
    return f"<section><h3>Next report</h3>{_detail_list(items)}</section>"


def _panel_history(r: dict) -> str:
    history = _history(r)
    count = len(history)
    if count == 0:
        body = '<p class="muted">No reported quarters from Yahoo.</p>'
        return f"<section><h3>Last {HISTORY_QUARTERS} reported quarters</h3>{body}</section>"

    if count >= HISTORY_QUARTERS:
        caption = f"Last {HISTORY_QUARTERS} reported quarters"
    else:
        caption = f"Last {count} reported quarter{'s' if count > 1 else ''} (all Yahoo has)"
    rows = []
    for q in history:
        key = _result_key(q["result"])
        rows.append(
            "<tr>"
            f"<td>{_long_iso_date(q['date'])}</td>"
            f'<td class="n">{_fmt_eps(q["eps_estimate"])}</td>'
            f'<td class="n">{_fmt_eps(q["eps_actual"])}</td>'
            f'<td class="n res-{key}">{_fmt_signed_pct(q["surprise_pct"])}</td>'
            f'<td class="res-{key}">{_result_html(q["result"])}</td>'
            "</tr>"
        )
    return (
        '<section><table class="earn-history">'
        f"<caption>{caption}</caption>"
        '<thead><tr><th scope="col">Date</th><th scope="col" class="n">EPS estimate</th>'
        '<th scope="col" class="n">Reported EPS</th><th scope="col" class="n">Surprise</th>'
        '<th scope="col">Result</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></section>"
    )


def _earnings_panel(r: dict) -> str:
    """The click-to-expand detail panel: everything in the tooltip, plus the
    last few quarters."""
    note = (
        f"Status: {html_lib.escape(str(r['earnings_status']))} · Data from Yahoo Finance. "
        "Beat, Miss and In line compare EPS only, not revenue, since Yahoo has no "
        "revenue estimates for past quarters."
    )
    return (
        '<div class="earn-panel"><div class="earn-panel-cols">'
        f"{_panel_last_report(r)}{_panel_next_report(r)}{_panel_history(r)}"
        f'</div><p class="earn-note">{note}</p></div>'
    )


# Whales Scan side / minute direction -> (CSS class, symbol, label). Green and
# red come with a symbol, so colour is never the only cue.
WHALE_SIDE_STYLES = {
    "buy": ("flow-buy", "▲", "likely buy"),
    "sell": ("flow-sell", "▼", "likely sell"),
    "unclear": ("flow-unclear", "", "unclear"),
    "up": ("flow-buy", "▲", "up"),
    "down": ("flow-sell", "▼", "down"),
    "flat": ("flow-unclear", "", "flat"),
}


def _fmt_dollars_short(value) -> str:
    """'$12.3M', '$1.25B', '$950K'."""
    if _is_missing(value):
        return "—"
    size = abs(value)
    if size >= 1e9:
        return f"${value / 1e9:.2f}B"
    if size >= 1e6:
        return f"${value / 1e6:.1f}M"
    if size >= 1e3:
        return f"${value / 1e3:.0f}K"
    return f"${value:,.0f}"


def _side_html(side: str, label: str | None = None) -> str:
    """'▲ likely buy' in green, '▼ likely sell' in red, or a muted label."""
    css, symbol, text = WHALE_SIDE_STYLES.get(side, ("flow-unclear", "", str(side)))
    mark = f'<span aria-hidden="true">{symbol}</span> ' if symbol else ""
    return f'<span class="{css}">{mark}{html_lib.escape(label or text)}</span>'


def _whale_detail(r: dict) -> dict | None:
    detail = r.get(DETAIL_FIELD)
    return detail if isinstance(detail, dict) else None


def _has_whales(r: dict) -> bool:
    """Anything to show in a detail row: at least one print or spike."""
    count = r.get("big_prints_count")
    return _whale_detail(r) is not None and not _is_missing(count) and count > 0


def _fmt_whales_cell(r: dict) -> str:
    """'4 prints · $12.3M · ▲ mostly buy (est.)' or '2 spikes · ~$8.1M · ▲ up',
    or a dash when nothing qualifies or there's no data."""
    if not _has_whales(r):
        return '<span class="muted">—</span>'
    detail = _whale_detail(r)
    count = r["big_prints_count"]
    total = _fmt_dollars_short(r["big_prints_dollars"])
    mostly = detail["mostly"]
    if detail["source"] == SOURCE_MINUTE:
        lead = f"{count} spike{'s' if count != 1 else ''} · ~{total}"
        direction = {"buy": "up", "sell": "down"}.get(mostly)
        tail = _side_html(direction) if direction else '<span class="flow-unclear">mixed</span>'
    else:
        lead = f"{count} print{'s' if count != 1 else ''} · {total}"
        tail = (_side_html(mostly, f"mostly {mostly} (est.)") if mostly in ("buy", "sell")
                else '<span class="flow-unclear">mixed (est.)</span>')
    return f"{lead} · {tail}"


def _whales_tooltip(r: dict) -> str:
    detail = _whale_detail(r)
    if detail is None:
        return "No Whales Scan data for this ticker"
    buy = _fmt_dollars_short(r["big_prints_buy_dollars"])
    sell = _fmt_dollars_short(r["big_prints_sell_dollars"])
    if detail["source"] == SOURCE_MINUTE:
        return (f"Up minutes {buy} · down minutes {sell}\n"
                "1-minute volume spikes, not individual trades")
    unclear = _fmt_dollars_short(detail["unclear_dollars"])
    return (f"Likely buy {buy} · likely sell {sell} · unclear {unclear}\n"
            "Buy/sell is a tick-rule estimate")


def _share_text(part: float, total: float) -> str:
    return f" ({part / total * 100:.0f}%)" if total else ""


def _alpaca_panel(r: dict, detail: dict, session_label: str) -> str:
    total = r["big_prints_dollars"]
    buy, sell = r["big_prints_buy_dollars"], r["big_prints_sell_dollars"]
    unclear = detail["unclear_dollars"]
    summary = _detail_list([
        ("Prints", str(r["big_prints_count"])),
        ("Total", _fmt_dollars_short(total)),
        ("Likely buy (est.)", _side_html("buy", _fmt_dollars_short(buy) + _share_text(buy, total))),
        ("Likely sell (est.)", _side_html("sell", _fmt_dollars_short(sell) + _share_text(sell, total))),
        ("Unclear", f'<span class="flow-unclear">{_fmt_dollars_short(unclear)}{_share_text(unclear, total)}</span>'),
    ])

    def print_rows(prints: list[dict], auction: bool) -> str:
        rows = []
        for p in prints:
            label = (f'<span class="flow-unclear">{html_lib.escape(p["auction"])}</span>'
                     if auction else _side_html(p["side"]))
            rows.append(
                "<tr>"
                f"<td>{html_lib.escape(p['time'])}</td>"
                f'<td class="n">{_fmt_price(p["price"])}</td>'
                f'<td class="n">{p["shares"]:,}</td>'
                f'<td class="n">{_fmt_dollars_short(p["dollars"])}</td>'
                f"<td>{label}</td>"
                f"<td>{html_lib.escape(str(p['exchange'] or '—'))}</td>"
                "</tr>"
            )
        return "".join(rows)

    def table(caption: str, prints: list[dict], auction: bool) -> str:
        last = "Auction" if auction else "Side (est.)"
        return (
            f'<table class="earn-history whale-prints"><caption>{caption}</caption>'
            '<thead><tr><th scope="col">Time (ET)</th><th scope="col" class="n">Price</th>'
            '<th scope="col" class="n">Shares</th><th scope="col" class="n">Value</th>'
            f'<th scope="col">{last}</th><th scope="col">Exchange</th></tr></thead>'
            f"<tbody>{print_rows(prints, auction)}</tbody></table>"
        )

    top = detail["top"]
    sections = [
        f"<section><h3>Whales Scan</h3>{summary}</section>",
        f"<section>{table(f'Largest {len(top)} print' + ('s' if len(top) != 1 else ''), top, False)}</section>",
    ]
    if detail["auctions"]:
        sections.append(
            f"<section>{table('Auction prints (listed, not counted above)', detail['auctions'], True)}</section>"
        )
    note = (
        f"Single trades worth at least ${detail['min_dollars']:,.0f} in the "
        f"{html_lib.escape(session_label or 'latest session')}, from {SOURCE_ALPACA}. "
        "Buy/sell is a tick-rule estimate (a trade above the last different price "
        "counts as a likely buy), not who actually traded."
    )
    if detail["excluded_big"]:
        note += (f" {detail['excluded_big']} print{'s' if detail['excluded_big'] != 1 else ''} this "
                 "big were left out as average-price, derivatively priced, contingent, late, "
                 "out-of-sequence or corrected.")
    return (f'<div class="earn-panel whale-panel"><div class="earn-panel-cols">{"".join(sections)}'
            f'</div><p class="earn-note">{note}</p></div>')


def _minute_panel(r: dict, detail: dict, session_label: str) -> str:
    up, down = r["big_prints_buy_dollars"], r["big_prints_sell_dollars"]
    summary = _detail_list([
        ("Spikes", str(r["big_prints_count"])),
        ("Approx. value", "~" + _fmt_dollars_short(r["big_prints_dollars"])),
        ("Up minutes", _side_html("up", _fmt_dollars_short(up))),
        ("Down minutes", _side_html("down", _fmt_dollars_short(down))),
        ("Median minute", f'<span class="mono">{detail["median_volume"]:,}</span> shares'),
    ])
    rows = []
    for s in detail["top"]:
        window = (f' <span class="tag whale-window">{s["window"]}</span>' if s["window"] else "")
        rows.append(
            "<tr>"
            f"<td>{html_lib.escape(s['time'])}{window}</td>"
            f'<td class="n">{s["volume"]:,}</td>'
            f'<td class="n">{s["multiple"]:g}×</td>'
            f'<td class="n">~{_fmt_dollars_short(s["dollars"])}</td>'
            f"<td>{_side_html(s['direction'])}</td>"
            "</tr>"
        )
    count = len(detail["top"])
    table = (
        f'<table class="earn-history whale-prints"><caption>Largest {count} spike'
        f"{'s' if count != 1 else ''}</caption>"
        '<thead><tr><th scope="col">Minute (ET)</th><th scope="col" class="n">Volume</th>'
        '<th scope="col" class="n">vs median</th><th scope="col" class="n">Approx. value</th>'
        '<th scope="col">Direction</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    note = (
        f"1-minute bars from Yahoo Finance in the {html_lib.escape(session_label or 'latest session')} "
        f"with volume at least {detail['spike_mult']:g}× the median minute. These are volume "
        "spikes, not individual trades; direction is the minute's close vs its open. The first "
        f"{OPEN_MINUTES} and last {CLOSE_MINUTES} minutes are heavy every day, so they're marked "
        "open/close."
    )
    if detail["suspect_minutes"]:
        note += (f" Yahoo's minute volumes are sometimes wrong: {detail['suspect_minutes']} "
                 f"minute{'s' if detail['suspect_minutes'] != 1 else ''} holding over "
                 f"{SUSPECT_SHARE_OF_DAY:.0%} of the day's volume were dropped as bad data.")
    return (f'<div class="earn-panel whale-panel"><div class="earn-panel-cols">'
            f"<section><h3>Whales Scan · volume spikes</h3>{summary}</section>"
            f"<section>{table}</section></div>"
            f'<p class="earn-note">{note}</p></div>')


def _whales_panel(r: dict, session_label: str = "") -> str:
    """The click-to-expand Whales Scan panel for one ticker."""
    detail = _whale_detail(r)
    if detail["source"] == SOURCE_MINUTE:
        return _minute_panel(r, detail, session_label)
    return _alpaca_panel(r, detail, session_label)


def _flow_rows(df: pd.DataFrame, whales: dict, min_score: int) -> list[dict]:
    """One row per --flow-tickers ticker for the watchlist table, saying where
    else on the page it appears."""
    by_ticker = {r["ticker"]: r for r in df.to_dict(orient="records")} if not df.empty else {}
    rows = []
    for ticker in whales.get("flow_tickers") or []:
        row = {"ticker": ticker, **whales["fields"].get(ticker, {})}
        scanned = by_ticker.get(ticker)
        if scanned is None:
            row["where"] = "Not in this scan"
        elif scanned["side"] in ("SHORT", "LONG") and scanned["score"] >= min_score:
            row["where"] = f"{scanned['side'].title()} table"
        else:
            row["where"] = "Scanned, below the cut"
        rows.append(row)
    return rows


def _rows_for(df: pd.DataFrame, side: str, min_score: int = 3) -> tuple[list[dict], int]:
    """Candidates for one side (SHORT or LONG) with a confluence score of at
    least min_score. Returns (rows, total candidates on that side before the
    score cut), so the dashboard can say how many were hidden.

    "side" is set in screener.py from the RSI/Bollinger signal OR a fresh
    band re-entry trigger, so triggered names are still eligible."""
    if df.empty:
        return [], 0
    on_side = df[df["side"] == side]
    subset = on_side[on_side["score"] >= min_score].copy()
    return subset.to_dict(orient="records"), len(on_side)


def _category_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """{category key: boolean mask over df}, from CARD_CATEGORIES."""
    return {
        key: rule(df).fillna(False).astype(bool) if not df.empty else pd.Series(dtype=bool)
        for key, (_, rule) in CARD_CATEGORIES.items()
    }


def _category_rows(df: pd.DataFrame, masks: dict[str, pd.Series]) -> list[dict]:
    """Every ticker once, for the category panel, each tagged with the
    categories it belongs to (space-separated, for data-cats). Sorted by score,
    then the most stretched RSI (furthest from 50), both highest first."""
    if df.empty:
        return []
    stretch = (pd.to_numeric(df["rsi"], errors="coerce") - 50).abs().fillna(-1)
    ordered = df.assign(_stretch=stretch).sort_values(
        ["score", "_stretch"], ascending=[False, False], kind="mergesort"
    )
    rows = []
    for index, record in zip(ordered.index, ordered.drop(columns="_stretch").to_dict(orient="records")):
        record["categories"] = " ".join(key for key, mask in masks.items() if mask[index])
        rows.append(record)
    return rows


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Market Screen — {{ generated_date }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,500&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #14171c;
    --panel: #1b1f26;
    --panel-raised: #20242c;
    --border: #2c313b;
    --text: #ece8de;
    --text-muted: #8b909b;
    --gold: #c9a227;
    --rust: #c1584a;
    --teal: #3f9c8a;
    --slate: #6b7280;
    /* Earnings results: brighter than teal/rust so they don't read as long/short. */
    --beat: #4ade80;
    --miss: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', sans-serif;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 48px 24px 80px; }

  header.top {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 16px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 28px;
    margin-bottom: 36px;
  }
  h1.title {
    font-family: 'Newsreader', serif;
    font-weight: 500;
    font-size: 2.6rem;
    margin: 0;
    letter-spacing: -0.01em;
  }
  .meta { color: var(--text-muted); font-size: 0.92rem; margin-top: 6px; }
  .meta b { color: var(--text); font-weight: 500; }

  .stats {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1px;
    background: var(--border);
    border: 1px solid var(--border);
    margin-bottom: 44px;
  }
  .stat {
    background: var(--panel);
    padding: 22px 20px;
  }
  .stat .num {
    font-family: 'Newsreader', serif;
    font-size: 2.4rem;
    line-height: 1;
  }
  .stat .lbl {
    margin-top: 8px;
    font-size: 0.82rem;
    color: var(--text-muted);
  }
  .stat.short .num { color: var(--rust); }
  .stat.long .num { color: var(--teal); }
  .stat.watch .num { color: var(--gold); }
  .stat.trigger { background: rgba(201, 162, 39, 0.08); }
  .stat.trigger .num { color: var(--gold); }
  .stat.confluence { background: rgba(201, 162, 39, 0.08); }
  .stat.confluence .num { color: var(--gold); }

  /* Each card is a button that opens its category in the panel below. */
  button.stat {
    display: block;
    width: 100%;
    margin: 0;
    border: 0;
    border-radius: 0;
    color: inherit;
    font: inherit;
    text-align: left;
    cursor: pointer;
  }
  .stat .num, .stat .lbl, .stat .hint { display: block; }
  .stat .hint {
    margin-top: 10px;
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--text-muted);
    opacity: 0.7;
  }
  button.stat:hover { background: var(--panel-raised); }
  button.stat.trigger:hover, button.stat.confluence:hover { background: rgba(201, 162, 39, 0.14); }
  button.stat:hover .hint { color: var(--gold); opacity: 1; }
  button.stat:focus-visible { outline: 2px solid var(--gold); outline-offset: -2px; }
  button.stat[aria-pressed="true"] {
    background: rgba(201, 162, 39, 0.12);
    box-shadow: inset 0 0 0 2px var(--gold);
  }
  button.stat[aria-pressed="true"] .hint { color: var(--gold); opacity: 1; }

  .panel-actions { display: flex; align-items: center; gap: 10px; }
  button.category-close {
    background: none;
    border: 1px solid var(--border);
    border-radius: 3px;
    color: var(--text-muted);
    padding: 7px 14px;
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    cursor: pointer;
  }
  button.category-close:hover { color: var(--text); border-color: var(--text-muted); }
  button.category-close:focus-visible { outline: 2px solid var(--gold); outline-offset: 2px; }
  tr.off-cat { display: none; }
  .side { font-family: 'Inter', sans-serif; font-weight: 600; font-size: 0.8rem; }
  .side-short { color: var(--rust); }
  .side-long { color: var(--teal); }

  section.panel { margin-bottom: 40px; }
  .panel-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 14px;
  }
  .panel-head h2 {
    font-family: 'Newsreader', serif;
    font-weight: 500;
    font-size: 1.5rem;
    margin: 0;
  }
  .panel-head h2 .accent-short { color: var(--rust); }
  .panel-head h2 .accent-long { color: var(--teal); }
  .panel-sub { color: var(--text-muted); font-size: 0.88rem; }

  input.filter {
    background: var(--panel-raised);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 8px 12px;
    border-radius: 3px;
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    width: 200px;
  }
  input.filter:focus { outline: 1px solid var(--gold); border-color: var(--gold); }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
  }
  thead th {
    text-align: left;
    font-weight: 500;
    color: var(--text-muted);
    padding: 8px 14px;
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    white-space: nowrap;
    user-select: none;
  }
  thead th:hover { color: var(--text); }
  thead th.sorted::after { content: " \2193"; color: var(--gold); }
  thead th.sorted-asc::after { content: " \2191"; color: var(--gold); }
  tbody td {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
    white-space: nowrap;
  }
  tbody td.ticker-cell {
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    letter-spacing: 0.01em;
  }
  .ticker-cell a {
    color: inherit;
    text-decoration: none;
    border-bottom: 1px dotted var(--text-muted);
  }
  .ticker-cell a:hover {
    color: var(--gold);
    border-bottom-color: var(--gold);
  }
  tbody tr { border-left: 3px solid transparent; }
  tbody tr.strong-short { border-left-color: var(--rust); }
  tbody tr.watch-short { border-left-color: rgba(193, 88, 74, 0.4); }
  tbody tr.strong-long { border-left-color: var(--teal); }
  tbody tr.watch-long { border-left-color: rgba(63, 156, 138, 0.4); }
  tbody tr:hover { background: var(--panel-raised); }
  tbody tr.has-trigger { background: rgba(201, 162, 39, 0.07); }
  tbody tr.has-trigger:hover { background: rgba(201, 162, 39, 0.13); }

  .tag {
    display: inline-block;
    font-family: 'Inter', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 2px;
  }
  .tag.strong-short { background: rgba(193, 88, 74, 0.16); color: var(--rust); }
  .tag.watch-short { background: rgba(193, 88, 74, 0.08); color: var(--rust); }
  .tag.strong-long { background: rgba(63, 156, 138, 0.16); color: var(--teal); }
  .tag.watch-long { background: rgba(63, 156, 138, 0.08); color: var(--teal); }
  .tag.vol-buy { background: rgba(63, 156, 138, 0.16); color: var(--teal); }
  .tag.vol-sell { background: rgba(193, 88, 74, 0.16); color: var(--rust); }
  .tag.node-poc { background: rgba(201, 162, 39, 0.22); color: var(--gold); font-weight: 700; }
  .tag.node-hvn { background: rgba(201, 162, 39, 0.10); color: var(--gold); }
  .muted { color: var(--text-muted); }
  .score {
    display: inline-block;
    min-width: 2.6em;
    text-align: center;
    padding: 2px 6px;
    border-radius: 2px;
    font-weight: 600;
    background: rgba(107, 114, 128, 0.14);
    color: var(--text-muted);
  }
  .score.s3 { background: rgba(201, 162, 39, 0.16); color: var(--gold); }
  .score.s4 { background: var(--gold); color: var(--bg); font-weight: 700; }
  .tag.trig-short { background: var(--rust); color: var(--bg); font-weight: 700; }
  .tag.trig-long { background: var(--teal); color: var(--bg); font-weight: 700; }
  .tag.trig-low-volume { background: rgba(107, 114, 128, 0.16); color: var(--slate); }
  .tag.trig-none { background: none; color: var(--text-muted); font-weight: 400; padding: 0; }
  .tag.earn-beat { background: rgba(74, 222, 128, 0.12); color: var(--beat); }
  .tag.earn-miss { background: rgba(248, 113, 113, 0.12); color: var(--miss); }
  .tag.earn-inline { background: rgba(107, 114, 128, 0.14); color: var(--text-muted); }
  .tag.earn-none { background: none; color: var(--text-muted); font-weight: 400; padding: 0; }
  .tag.earn-soon { background: rgba(201, 162, 39, 0.16); color: var(--gold); }
  .res-beat { color: var(--beat); }
  .res-miss { color: var(--miss); }
  .res-inline, .res-none { color: var(--text-muted); }

  button.earn-toggle, button.whale-toggle {
    display: block;
    margin-top: 4px;
    padding: 1px 8px;
    background: none;
    border: 1px solid var(--border);
    border-radius: 2px;
    color: var(--text-muted);
    font-family: 'Inter', sans-serif;
    font-size: 0.72rem;
    font-weight: 500;
    cursor: pointer;
  }
  button.earn-toggle:hover, button.whale-toggle:hover { color: var(--text); border-color: var(--text-muted); }
  button.earn-toggle:focus-visible, button.whale-toggle:focus-visible { outline: 2px solid var(--gold); outline-offset: 2px; }
  button.earn-toggle[aria-expanded="true"], button.whale-toggle[aria-expanded="true"] { color: var(--gold); border-color: var(--gold); }

  /* Whales Scan: likely buy / up in green, likely sell / down in red. */
  .flow-buy { color: var(--beat); }
  .flow-sell { color: var(--miss); }
  .flow-unclear { color: var(--text-muted); }
  .tag.whale-window { background: rgba(107, 114, 128, 0.14); color: var(--text-muted); margin-left: 4px; }
  tbody td.whales-cell {
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    line-height: 1.7;
    white-space: normal;
    min-width: 12rem;
  }

  tr.earn-detail[hidden], tr.whale-detail[hidden] { display: none; }
  tbody tr.earn-detail, tbody tr.earn-detail:hover,
  tbody tr.whale-detail, tbody tr.whale-detail:hover { background: var(--panel); }
  tbody tr.earn-detail > td, tbody tr.whale-detail > td {
    padding: 16px 20px 18px;
    font-family: 'Inter', sans-serif;
    font-size: 0.82rem;
    white-space: normal;
  }
  .earn-panel-cols {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(17rem, 1fr));
    gap: 16px 32px;
  }
  .earn-panel h3, .earn-history caption {
    font-family: 'Inter', sans-serif;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    text-align: left;
    margin: 0 0 8px;
  }
  .earn-panel dl { display: grid; grid-template-columns: auto 1fr; gap: 4px 14px; margin: 0; }
  .earn-panel dt { color: var(--text-muted); }
  .earn-panel dd { margin: 0; }
  .earn-panel p { margin: 0; }
  .earn-panel .mono { font-family: 'IBM Plex Mono', monospace; }
  table.earn-history { width: auto; font-size: 0.8rem; }
  .earn-history thead th {
    cursor: default;
    padding: 3px 14px 3px 0;
    font-size: 0.72rem;
  }
  .earn-history thead th:hover { color: var(--text-muted); }
  .earn-history tbody tr { border-left: none; }
  .earn-history tbody tr:hover { background: none; }
  .earn-history tbody td { padding: 3px 14px 3px 0; font-size: 0.78rem; }
  .earn-history .n { text-align: right; }
  .earn-panel .earn-note { margin-top: 14px; color: var(--text-muted); font-size: 0.76rem; }
  tbody td.earnings-cell {
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    line-height: 1.7;
    white-space: normal;
    min-width: 15rem;
  }
  .table-scroll { overflow-x: auto; }
  {% if show_earnings or show_whales %}.wrap { max-width: {{ 1760 if show_earnings and show_whales else 1560 }}px; }{% endif %}

  .empty-note { color: var(--text-muted); padding: 20px 14px; font-style: italic; }

  footer {
    margin-top: 56px;
    padding-top: 24px;
    border-top: 1px solid var(--border);
    color: var(--text-muted);
    font-size: 0.8rem;
    max-width: 760px;
  }
  footer p { margin: 0 0 10px; }

  @media (max-width: 720px) {
    .stats { grid-template-columns: repeat(2, 1fr); }
    .panel-head { flex-wrap: wrap; }
    h1.title { font-size: 2rem; }
    table { font-size: 0.78rem; }
    thead th, tbody td { padding: 8px 8px; }
  }
</style>
</head>
<body>
<div class="wrap">

  <header class="top">
    <div>
      <h1 class="title">Market Screen</h1>
      <div class="meta">Generated <b>{{ generated_date }}</b> &middot; Universe: <b>{{ universe_label }}</b> &middot; {{ total_scanned }} tickers scanned &middot; penny stocks (&lt; ${{ min_price }}) excluded</div>
    </div>
  </header>

  {% macro card(key, css='') -%}
    <button type="button" class="stat {{ css }}" data-cat="{{ key }}" data-title="{{ category_titles[key] }}" aria-pressed="false" aria-controls="category-panel">
      <span class="num">{{ category_counts[key] }}</span>
      <span class="lbl">{{ caller() }}</span>
      <span class="hint">Click to view</span>
    </button>
  {%- endmacro %}
  <div class="stats">
    {% call card('full_confluence', 'confluence') %}Full-confluence setups, 4/4 ({{ full_short_count }} short / {{ full_long_count }} long){% endcall %}
    {% call card('triggers', 'trigger') %}Confirmed re-entry triggers today ({{ short_trigger_count }} short / {{ long_trigger_count }} long){% endcall %}
    {% call card('strong_short', 'short') %}Strong short signals (RSI &ge; {{ rsi_overbought }} and price at/above upper band){% endcall %}
    {% call card('strong_long', 'long') %}Strong long signals (RSI &le; {{ rsi_oversold }} and price at/below lower band){% endcall %}
    {% call card('watch', 'watch') %}On watch — only one condition triggered{% endcall %}
    {% call card('all') %}Total tickers with usable data{% endcall %}
  </div>

  <section class="panel category-panel" id="category-panel" aria-labelledby="category-title" hidden>
    <div class="panel-head">
      <div>
        <h2 id="category-title"></h2>
        <div class="panel-sub">Every score, not just {{ min_score }}/4 or higher &middot; highest score first, then most stretched RSI</div>
      </div>
      <div class="panel-actions">
        <input type="text" class="filter" data-table="category-table" placeholder="Filter ticker…" aria-label="Filter ticker" />
        <button type="button" class="category-close">Close</button>
      </div>
    </div>
    <p class="empty-note category-empty" hidden>No stocks in this category today.</p>
    {{ category_table }}
  </section>

  <section class="panel">
    <div class="panel-head">
      <div>
        <h2><span class="accent-short">Short candidates</span> — overbought</h2>
        <div class="panel-sub">Showing {{ short_shown }} of {{ short_total }} short candidates that scored {{ min_score }}/4 or higher &middot; highest score first</div>
      </div>
      <input type="text" class="filter" data-table="short-table" placeholder="Filter ticker…" />
    </div>
    {{ short_table }}
  </section>

  <section class="panel">
    <div class="panel-head">
      <div>
        <h2><span class="accent-long">Long candidates</span> — oversold</h2>
        <div class="panel-sub">Showing {{ long_shown }} of {{ long_total }} long candidates that scored {{ min_score }}/4 or higher &middot; highest score first</div>
      </div>
      <input type="text" class="filter" data-table="long-table" placeholder="Filter ticker…" />
    </div>
    {{ long_table }}
  </section>

  {% if flow_table %}
  <section class="panel">
    <div class="panel-head">
      <div>
        <h2>Whales Scan watchlist</h2>
        <div class="panel-sub">The tickers you asked for with --flow-tickers, whether or not they made the tables above</div>
      </div>
    </div>
    {{ flow_table }}
  </section>
  {% endif %}

  <footer>
    <p>Click any of the cards at the top to list every stock in that category, whatever its score. The Short and Long tables only list candidates scoring {{ min_score }}/4 or higher.</p>
    <p>Signals come from price-only technical indicators (RSI-{{ rsi_period }}, {{ bb_period }}-day Bollinger Bands at {{ bb_std }}&sigma;, and {{ ma_periods }}-day moving averages) run against daily closing data. They flag stocks that look statistically stretched relative to their own recent history — not a prediction of what happens next, and not a recommendation to buy, sell, or trade any option. Verify a name's chart, news, earnings date, and options liquidity before acting, and size any position for the risk you're comfortable with.</p>
    <p>The <b>Score</b> counts how many of four criteria line up in the trade's direction, one point each: (1) RSI at the extreme, (2) price at/through the Bollinger Band, (3) <b>Volume</b> beating its {{ volume_avg_period }}-day SMA in the trade's direction (selling volume for a short, buying volume for a long, read from the candle's close vs open, currently &ge;{{ volume_ratio_min }}&times; the SMA), and (4) <b>Profile</b>: the close sitting within {{ vp_tolerance_pct }}% of the Volume Profile's POC or an HVN. A high score means more of your criteria agree. It is not a measured win rate.</p>
    <p>The volume profile is approximated from daily bars (each day's volume spread across its high-low range) over the prior {{ vp_lookback }} trading days in {{ vp_rows }} price rows, excluding today so today's volume can't create the node it's tested against. A true profile uses intraday trades, so treat nodes as zones, and compare against your own chart's profile settings, since a different lookback can move the POC.</p>
    <p>The <b>Trigger</b> column is a same-day entry confirmation, separate from the RSI/Bollinger signal above it: it fires when price closes back <i>inside</i> a band it had closed outside of the day before, on volume at or above its {{ volume_avg_period }}-day average (currently &ge;{{ volume_ratio_min }}&times;). A <b>re-entry, low volume</b> tag means the price action happened but without that volume backing — weaker evidence. Rows with a confirmed trigger get a subtle highlight so they're easy to spot.</p>
    {% if show_earnings %}<p>The <b>Earnings</b> column is information only and doesn't affect the score or the sort order. It flags a report in the last {{ earnings_recent_days }} days or the next {{ earnings_soon_days }} days, and sorts by days until the next report. Click <b>View earnings details</b> for the full details and the last {{ earnings_history_quarters }} reported quarters, or hover the cell for a summary. Data comes from Yahoo Finance. Beat and miss compare EPS only, since Yahoo has no revenue estimates for past quarters; revenue in the details is the reported figure, in the company's reporting currency.</p>{% endif %}
    {% if show_whales and whales_source == source_alpaca %}<p>The <b>Whales Scan</b> column lists single trades worth at least ${{ '{:,.0f}'.format(whales_min_dollars) }} in the {{ whales_session }}, from <b>Alpaca's SIP feed</b> (every US exchange plus off-exchange venues). <b>Buy/sell is an estimate</b> by the tick rule (a trade above the last different price counts as a likely buy), not who actually traded. Opening and closing auction prints are listed separately and not counted, and average-price, derivatively priced, contingent, late, out-of-sequence and corrected prints are left out. Large funds often split orders into many small pieces, so the Whales Scan won't catch everything. Information only: it doesn't affect the score or the sort order.</p>{% endif %}
    {% if show_whales and whales_source == source_minute %}<p>The <b>Whales Scan</b> column uses <b>1-minute volume from Yahoo Finance</b>, because no Alpaca SIP data was available: it flags minutes in the {{ whales_session }} with volume at least {{ '%g'|format(whales_spike_mult) }}&times; the session's median minute. These are <b>volume spikes, not individual trades</b>, and up/down is an estimate from the minute's close vs its open. Yahoo's minute volumes are sometimes wrong, so treat spikes with care. Large funds often split orders into many small pieces, so the Whales Scan won't catch everything. Information only: it doesn't affect the score or the sort order.</p>{% endif %}
  </footer>

</div>

<script>
  // A stock row can have detail rows right after it (earnings, Whales Scan),
  // linked by data-detail-for="<ticker>". Sorting and filtering move and hide
  // the stock rows, and take its detail rows along. These look only at the
  // table's own rows (tBodies/tHead), not the small tables inside a panel.
  function stockRows(table) {
    return Array.from(table.tBodies[0].rows).filter(row => !row.hasAttribute('data-detail-for'));
  }
  function detailRows(table) {
    const details = new Map();
    Array.from(table.tBodies[0].rows).forEach(row => {
      const ticker = row.getAttribute('data-detail-for');
      if (ticker === null) return;
      if (!details.has(ticker)) details.set(ticker, []);
      details.get(ticker).push(row);
    });
    return details;
  }

  function filterTable(inputEl) {
    const tableId = inputEl.getAttribute('data-table');
    const table = document.getElementById(tableId);
    if (!table) return;
    const query = inputEl.value.trim().toUpperCase();
    const details = detailRows(table);
    stockRows(table).forEach(row => {
      const ticker = row.getAttribute('data-ticker') || '';
      const display = ticker.includes(query) ? '' : 'none';
      row.style.display = display;
      // Open/closed is a detail row's `hidden` attribute, so this keeps it.
      (details.get(ticker) || []).forEach(detail => { detail.style.display = display; });
    });
  }
  document.querySelectorAll('input.filter').forEach(inp => {
    inp.addEventListener('input', () => filterTable(inp));
  });

  // Re-append stock rows in this order, each with its detail row right after.
  function placeRows(table, rows) {
    const tbody = table.tBodies[0];
    const details = detailRows(table);
    rows.forEach(row => {
      tbody.appendChild(row);
      (details.get(row.getAttribute('data-ticker')) || []).forEach(detail => tbody.appendChild(detail));
    });
  }

  function sortTable(table, colIndex, numeric) {
    const rows = stockRows(table);
    const headers = Array.from(table.tHead.rows[0].cells);
    const th = headers[colIndex];
    const asc = !th.classList.contains('sorted');

    headers.forEach(h => h.classList.remove('sorted', 'sorted-asc'));
    th.classList.add(asc ? 'sorted' : 'sorted-asc');

    rows.sort((a, b) => {
      let av = a.cells[colIndex].getAttribute('data-sort') ?? a.cells[colIndex].textContent.trim();
      let bv = b.cells[colIndex].getAttribute('data-sort') ?? b.cells[colIndex].textContent.trim();
      if (numeric) {
        av = parseFloat(av); bv = parseFloat(bv);
        if (isNaN(av)) av = -Infinity;
        if (isNaN(bv)) bv = -Infinity;
        return asc ? av - bv : bv - av;
      }
      return asc ? String(av).localeCompare(String(bv)) : String(bv).localeCompare(String(av));
    });
    placeRows(table, rows);
  }

  document.querySelectorAll('table.screen').forEach(table => {
    Array.from(table.tHead.rows[0].cells).forEach((th, idx) => {
      th.addEventListener('click', () => sortTable(table, idx, th.getAttribute('data-numeric') === '1'));
    });
  });

  // [closed label, open label] for each kind of expand button.
  const toggleLabels = {
    'earn-toggle': ['View earnings details', 'Hide earnings details'],
    'whale-toggle': ['View whales scan', 'Hide whales scan'],
  };
  document.querySelectorAll('button.earn-toggle, button.whale-toggle').forEach(button => {
    const labels = toggleLabels[button.classList.contains('whale-toggle') ? 'whale-toggle' : 'earn-toggle'];
    button.addEventListener('click', () => {
      const detail = document.getElementById(button.getAttribute('aria-controls'));
      if (!detail) return;
      const open = button.getAttribute('aria-expanded') !== 'true';
      button.setAttribute('aria-expanded', String(open));
      button.textContent = open ? labels[1] : labels[0];
      detail.hidden = !open;
    });
  });

  // Summary cards. Each card opens the category panel, which shows the rows
  // whose data-cats include the card's category; other rows get .off-cat.
  // One category at a time: the same card again, or Close, hides the panel.
  (function () {
    const panel = document.getElementById('category-panel');
    const table = document.getElementById('category-table');
    if (!panel || !table) return;
    const cards = Array.from(document.querySelectorAll('button.stat[data-cat]'));
    const title = document.getElementById('category-title');
    const filter = panel.querySelector('input.filter');
    const emptyNote = panel.querySelector('.category-empty');
    const scroller = table.closest('.table-scroll');

    function pressCard(pressed) {
      cards.forEach(card => {
        const on = card === pressed;
        card.setAttribute('aria-pressed', String(on));
        card.querySelector('.hint').textContent = on ? 'Click to hide' : 'Click to view';
      });
    }

    function openCategory(card) {
      const key = card.getAttribute('data-cat');
      pressCard(card);

      // Back to the default order (score, then most stretched RSI), unfiltered.
      const rows = stockRows(table);
      rows.sort((a, b) => Number(a.getAttribute('data-order')) - Number(b.getAttribute('data-order')));
      placeRows(table, rows);
      Array.from(table.tHead.rows[0].cells).forEach(h => h.classList.remove('sorted', 'sorted-asc'));
      filter.value = '';
      filterTable(filter);

      const details = detailRows(table);
      let count = 0;
      rows.forEach(row => {
        const inCategory = (row.getAttribute('data-cats') || '').split(' ').includes(key);
        row.classList.toggle('off-cat', !inCategory);
        (details.get(row.getAttribute('data-ticker')) || [])
          .forEach(detail => detail.classList.toggle('off-cat', !inCategory));
        if (inCategory) count += 1;
      });

      title.textContent = card.getAttribute('data-title') + ' — ' + count + (count === 1 ? ' stock' : ' stocks');
      emptyNote.hidden = count > 0;
      scroller.hidden = count === 0;
      filter.hidden = count === 0;
      panel.hidden = false;
      panel.scrollIntoView({ block: 'nearest' });
    }

    function closeCategory() {
      const pressed = cards.find(card => card.getAttribute('aria-pressed') === 'true');
      pressCard(null);
      panel.hidden = true;
      return pressed;
    }

    cards.forEach(card => {
      card.addEventListener('click', () => {
        if (card.getAttribute('aria-pressed') === 'true') closeCategory();
        else openCategory(card);
      });
    });
    panel.querySelector('button.category-close').addEventListener('click', () => {
      const pressed = closeCategory();
      if (pressed) pressed.focus();
    });
  })();
</script>
</body>
</html>
"""

TABLE_TEMPLATE = r"""
<div class="table-scroll">
<table id="{{ table_id }}" class="screen">
  <thead>
    <tr>
      {% for label, numeric in columns %}<th{% if numeric %} data-numeric="1"{% endif %}>{{ label }}</th>{% endfor %}
    </tr>
  </thead>
  <tbody>
    {% for r in rows %}
    {% set has_details = show_earnings and r|has_earnings %}
    {% set detail_id = table_id ~ '-earnings-' ~ loop.index %}
    {% set has_whales = show_whales and r|has_whales %}
    {% set whale_id = table_id ~ '-whales-' ~ loop.index %}
    {# In the category panel every row starts hidden (off-cat) until a card shows its category. #}
    <tr class="{{ r.signal|lower|replace('_', '-') }}{{ ' has-trigger' if r.trigger in ('SHORT_TRIGGER', 'LONG_TRIGGER') else '' }}{{ ' off-cat' if category_mode else '' }}" data-ticker="{{ r.ticker }}"{% if category_mode %} data-cats="{{ r.categories }}" data-order="{{ loop.index }}"{% endif %}>
      <td class="ticker-cell"><a href="{{ r.ticker|chart_url }}" target="_blank" rel="noopener noreferrer">{{ r.ticker }}</a></td>
      {% if category_mode %}<td data-sort="{{ r.side }}">{% if r.side == 'SHORT' %}<span class="side side-short">Short</span>{% elif r.side == 'LONG' %}<span class="side side-long">Long</span>{% else %}<span class="muted">—</span>{% endif %}</td>{% endif %}
      <td data-sort="{{ r.score }}"><span class="score s{{ r.score }}">{{ r.score }}/4</span></td>
      <td data-sort="{{ r.close }}">${{ '%.2f'|format(r.close) }}</td>
      <td data-sort="{{ r.pct_change_1d }}">{{ r.pct_change_1d|pct }}</td>
      <td data-sort="{{ r.rsi }}">{{ '%.1f'|format(r.rsi) if r.rsi is not none else '—' }}</td>
      <td data-sort="{{ r.percent_b }}">{{ '%.2f'|format(r.percent_b) if r.percent_b is not none else '—' }}</td>
      <td>{{ r.trend }}</td>
      <td><span class="tag {{ r.signal|lower|replace('_', '-') }}">{{ signal_labels[r.signal] }}</span></td>
      <td data-sort="{{ r.volume_ratio }}">{% if r.vol_signal == 'BUYING' %}<span class="tag vol-buy">Buying {{ r.volume_ratio|ratio }}</span>{% elif r.vol_signal == 'SELLING' %}<span class="tag vol-sell">Selling {{ r.volume_ratio|ratio }}</span>{% else %}<span class="muted">{{ r.volume_ratio|ratio }}</span>{% endif %}</td>
      <td title="POC {{ r.poc|price }} ({{ r.poc_dist_pct|pct }} from close)">{% if r.vp_node == 'POC' %}<span class="tag node-poc">At POC {{ r.vp_node_price|price }}</span>{% elif r.vp_node == 'HVN' %}<span class="tag node-hvn">At HVN {{ r.vp_node_price|price }}</span>{% else %}<span class="muted">—</span>{% endif %}</td>
      {% if show_earnings %}<td class="earnings-cell" data-sort="{{ r.days_until_next if r.days_until_next is not none else '' }}" title="{{ r|earnings_tooltip|e }}">{{ r|earnings_cell }}{% if has_details %}<button type="button" class="earn-toggle" aria-expanded="false" aria-controls="{{ detail_id }}">View earnings details</button>{% endif %}</td>{% endif %}
      {% if show_whales %}<td class="whales-cell" data-sort="{{ r.big_prints_dollars if r.big_prints_dollars is not none else '' }}" title="{{ r|whales_tooltip|e }}">{{ r|whales_cell }}{% if has_whales %}<button type="button" class="whale-toggle" aria-expanded="false" aria-controls="{{ whale_id }}">View whales scan</button>{% endif %}</td>{% endif %}
      <td><span class="tag {{ trigger_class.get(r.trigger, 'trig-none') }}">{{ trigger_labels.get(r.trigger, r.trigger) }}</span></td>
    </tr>
    {% if has_details %}
    <tr class="earn-detail {{ r.signal|lower|replace('_', '-') }}{{ ' off-cat' if category_mode else '' }}" id="{{ detail_id }}" data-detail-for="{{ r.ticker }}" hidden>
      <td colspan="{{ columns|length }}">{{ r|earnings_panel }}</td>
    </tr>
    {% endif %}
    {% if has_whales %}
    <tr class="whale-detail {{ r.signal|lower|replace('_', '-') }}{{ ' off-cat' if category_mode else '' }}" id="{{ whale_id }}" data-detail-for="{{ r.ticker }}" hidden>
      <td colspan="{{ columns|length }}">{{ r|whales_panel(whales_session) }}</td>
    </tr>
    {% endif %}
    {% else %}
    {# The category panel has its own empty message outside the table. #}
    {% if not category_mode %}<tr><td colspan="{{ columns|length }}" class="empty-note">No setups scored {{ min_score }}/4 or higher today.</td></tr>{% endif %}
    {% endfor %}
  </tbody>
</table>
</div>
"""


# The --flow-tickers watchlist: every ticker asked for, even ones that aren't
# in the scan, with the same Whales Scan cell and expandable details.
FLOW_TABLE_TEMPLATE = r"""
<div class="table-scroll">
<table id="flow-table" class="screen">
  <thead>
    <tr><th>Ticker</th><th>On this page</th><th data-numeric="1">Whales Scan</th></tr>
  </thead>
  <tbody>
    {% for r in rows %}
    {% set whale_id = 'flow-table-whales-' ~ loop.index %}
    <tr data-ticker="{{ r.ticker }}">
      <td class="ticker-cell"><a href="{{ r.ticker|chart_url }}" target="_blank" rel="noopener noreferrer">{{ r.ticker }}</a></td>
      <td class="muted">{{ r.where }}</td>
      <td class="whales-cell" data-sort="{{ r.big_prints_dollars if r.big_prints_dollars is not none else '' }}" title="{{ r|whales_tooltip|e }}">{{ r|whales_cell }}{% if r|has_whales %}<button type="button" class="whale-toggle" aria-expanded="false" aria-controls="{{ whale_id }}">View whales scan</button>{% endif %}</td>
    </tr>
    {% if r|has_whales %}
    <tr class="whale-detail" id="{{ whale_id }}" data-detail-for="{{ r.ticker }}" hidden>
      <td colspan="3">{{ r|whales_panel(whales_session) }}</td>
    </tr>
    {% endif %}
    {% endfor %}
  </tbody>
</table>
</div>
"""


def write_html_dashboard(
    df: pd.DataFrame,
    output_path: str,
    universe_label: str,
    min_price: float,
    rsi_period: int,
    rsi_overbought: float,
    rsi_oversold: float,
    bb_period: int,
    bb_std: float,
    ma_periods: str = "20/50/200",
    volume_avg_period: int = 20,
    volume_ratio_min: float = 1.0,
    vp_lookback: int = 90,
    vp_rows: int = 24,
    vp_tolerance_pct: float = 1.0,
    min_score: int = 3,
    earnings_recent_days: int = 7,
    earnings_soon_days: int = 14,
    whales: dict | None = None,
) -> str:
    env = Environment(loader=BaseLoader())
    env.filters["pct"] = _fmt_signed_pct
    env.filters["chart_url"] = _chart_url
    env.filters["ratio"] = _fmt_ratio
    env.filters["price"] = _fmt_price
    env.filters["earnings_cell"] = _fmt_earnings_cell
    env.filters["earnings_tooltip"] = _earnings_tooltip
    env.filters["earnings_panel"] = _earnings_panel
    env.filters["has_earnings"] = _has_earnings
    env.filters["whales_cell"] = _fmt_whales_cell
    env.filters["whales_tooltip"] = _whales_tooltip
    env.filters["whales_panel"] = _whales_panel
    env.filters["has_whales"] = _has_whales
    # --no-earnings / --no-flow leave these columns out of the results altogether.
    show_earnings = "earnings_status" in df.columns
    show_whales = "big_prints_source" in df.columns
    whales = whales or {}
    whales_session = whales.get("session_label") or ""
    table_tpl = env.from_string(TABLE_TEMPLATE)
    page_tpl = env.from_string(HTML_TEMPLATE)

    short_rows, short_total = _rows_for(df, "SHORT", min_score)
    long_rows, long_total = _rows_for(df, "LONG", min_score)
    masks = _category_masks(df)
    category_counts = {key: int(mask.sum()) for key, mask in masks.items()}

    def render_table(table_id: str, rows: list[dict], category_mode: bool = False) -> str:
        return table_tpl.render(
            table_id=table_id,
            rows=rows,
            min_score=min_score,
            show_earnings=show_earnings,
            show_whales=show_whales,
            whales_session=whales_session,
            category_mode=category_mode,
            columns=_table_columns(show_earnings, show_side=category_mode, show_whales=show_whales),
            signal_labels=SIGNAL_LABELS,
            trigger_labels=TRIGGER_LABELS,
            trigger_class=TRIGGER_CSS_CLASS,
        )

    def in_category(key: str, column: str, value: str) -> int:
        """How many of a category's rows have df[column] == value."""
        return int((masks[key] & (df[column] == value)).sum()) if not df.empty else 0

    html = page_tpl.render(
        generated_date=dt.datetime.now().strftime("%B %d, %Y at %I:%M %p"),
        universe_label=universe_label,
        total_scanned=len(df),
        min_price=f"{min_price:.2f}",
        rsi_overbought=int(rsi_overbought),
        rsi_oversold=int(rsi_oversold),
        rsi_period=rsi_period,
        bb_period=bb_period,
        bb_std=bb_std,
        ma_periods=ma_periods,
        volume_avg_period=volume_avg_period,
        volume_ratio_min=volume_ratio_min,
        vp_lookback=vp_lookback,
        vp_rows=vp_rows,
        vp_tolerance_pct=vp_tolerance_pct,
        show_earnings=show_earnings,
        earnings_recent_days=earnings_recent_days,
        earnings_soon_days=earnings_soon_days,
        earnings_history_quarters=HISTORY_QUARTERS,
        category_counts=category_counts,
        category_titles={key: title for key, (title, _) in CARD_CATEGORIES.items()},
        full_short_count=in_category("full_confluence", "side", "SHORT"),
        full_long_count=in_category("full_confluence", "side", "LONG"),
        short_trigger_count=in_category("triggers", "trigger", "SHORT_TRIGGER"),
        long_trigger_count=in_category("triggers", "trigger", "LONG_TRIGGER"),
        min_score=min_score,
        short_shown=len(short_rows),
        short_total=short_total,
        long_shown=len(long_rows),
        long_total=long_total,
        short_table=render_table("short-table", short_rows),
        long_table=render_table("long-table", long_rows),
        category_table=render_table("category-table", _category_rows(df, masks), category_mode=True),
        show_whales=show_whales,
        whales_source=whales.get("source"),
        whales_session=whales_session or "latest session",
        whales_min_dollars=whales.get("min_dollars", 1_000_000),
        whales_spike_mult=whales.get("spike_mult", 10),
        source_alpaca=SOURCE_ALPACA,
        source_minute=SOURCE_MINUTE,
        flow_table=(
            env.from_string(FLOW_TABLE_TEMPLATE).render(
                rows=_flow_rows(df, whales, min_score), whales_session=whales_session,
            )
            if show_whales and whales.get("flow_tickers") else ""
        ),
    )

    Path(output_path).write_text(html, encoding="utf-8")
    return output_path