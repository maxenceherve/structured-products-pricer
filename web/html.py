"""HTML pieces in the site's style: numbers, tables, the headline and the Greek cards.

Pure functions that return strings. The Streamlit pages show them with ``st.markdown``; the
classes they use are styled in ``web/assets/style.css``.
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping, Sequence
from typing import Any

from web.explain import Card, spaced

# digits shown for each Greek, everywhere on the site, and its unit
GREEK_CELLS = {
    "Delta (%)": (2, "per +1 % on the underlying"),
    "Gamma (%)": (2, "Δ change per +1 %"),
    "Vega (%)": (3, "per vol point"),
    "Theta (%)": (4, "per day"),
    "Rho (%)": (4, "per basis point"),
}


def md(text: str) -> str:
    """A sentence written in Markdown (only ``**bold**``) as HTML."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text))


def number(value: float, digits: int = 2, signed: bool = True) -> str:
    """A number, in red when negative; zero within rounding is shown as zero."""
    if abs(value) < 0.5 * 10.0**-digits:
        value = 0.0
    text = f"{value:+.{digits}f}" if signed and value else f"{value:.{digits}f}"
    return f'<span class="neg">{text}</span>' if value < 0 else text


def side_class(name: str) -> str:
    """Green for a long leg, red for a short one, bold for a total."""
    if name.startswith(("Long", "Buy")):
        return "pos fw-semibold"
    if name.startswith(("Short", "Sell")):
        return "neg fw-semibold"
    return "fw-bold"


def table(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    total: bool = False,
    compact: bool = False,
    row_classes: Sequence[str] = (),
    kind: str = "",
) -> str:
    """A results table; ``total`` underlines the last row, ``compact`` fits many columns.

    ``row_classes`` styles each row (a greyed-out line), ``kind`` adds a class to the table.
    """
    last = len(rows) - 1
    head = "".join(f"<th>{h}</th>" for h in header)
    body = []
    for i, row in enumerate(rows):
        css = "total-row" if total and i == last else (row_classes[i] if row_classes else "")
        cells = "".join(f"<td>{cell}</td>" for cell in row)
        body.append(f'<tr class="{css}">{cells}</tr>')
    classes = " ".join(c for c in ("result-table", "compact-table" if compact else "", kind) if c)
    return (
        f'<div class="table-wrap"><table class="{classes}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def bricks_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """The bricks of a product, the same table for every product: price and Greeks.

    A Greek of None is not available (yet). More than one brick ends with a total row.
    """
    body = []
    for row in rows:
        cells = [
            f'<span class="{side_class(row["Brick"])}">{html.escape(row["Brick"])}</span>',
            html.escape(row["Terms"]),
            number(row["Price (%)"], 2),
        ]
        for key, (digits, _) in GREEK_CELLS.items():
            value = row[key]
            cells.append("" if value is None else number(value, digits))
        body.append(cells)
    return table(["Brick", "Terms", "Price (%)", *GREEK_CELLS], body, len(rows) > 1, True)


def scenario_table(
    level_label: str,
    levels: Sequence[float],
    rows: Sequence[tuple[str, Sequence[float]]],
    breakevens: Sequence[float] = (),
) -> str:
    """What is paid at a few final levels: one line per level, one column per amount.

    The breakevens are given above the table; the line of today's level (100 %) is marked.
    """
    head = f"<th>{level_label}</th>" + "".join(f"<th>{name}</th>" for name, _ in rows)
    body = []
    for i, level in enumerate(levels):
        cells = [f'<td class="scenario-level">{level:g} %</td>']
        for name, values in rows:
            v = values[i]
            if v != v:  # nan: this case cannot happen at this level
                cells.append('<td class="text-muted">n/a</td>')
            elif name.startswith(("P&L", "Gain")):
                cells.append(f"<td>{number(v, 2)}</td>")
            else:
                cells.append(f"<td>{v:.2f}</td>")
        today = ' class="scenario-today"' if level == 100.0 else ""
        body.append(f"<tr{today}>{''.join(cells)}</tr>")
    badges = ""
    if breakevens:
        badges = (
            '<div class="mb-2"><span class="scenario-badge-label">Breakeven</span>'
            + "".join(f'<span class="badge">{b:.1f} %</span>' for b in breakevens)
            + "</div>"
        )
    return (
        f'{badges}<div class="scenario-wrap"><table class="result-table scenario-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def scenario_block(title: str, table_html: str, notes: Sequence[str] = ()) -> str:
    """The table of what is paid, its title and its notes, centred under the payoff chart."""
    paragraphs = "".join(f'<p class="field-help">{html.escape(n)}</p>' for n in notes)
    return f'<div class="scenario-block"><h6>{title}</h6>{table_html}{paragraphs}</div>'


def kpi(label: str, value: str, sub: str, featured: bool = False) -> str:
    """A headline number with its label and a short explanation."""
    kind = "kpi kpi-featured" if featured else "kpi"
    return (
        f'<div class="{kind}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'
    )


def headline(name: str, price: str, price_sub: str, greeks: Mapping[str, Any] | None) -> str:
    """The numbers at the top of every product page: the price and the five Greeks.

    ``greeks`` None shows them as being computed, a Greek of None as not available.
    """
    cells = []
    for key, (digits, unit) in GREEK_CELLS.items():
        value = None if greeks is None else greeks[key]
        text = "..." if greeks is None else "n/a" if value is None else f"{value:+.{digits}f} %"
        cells.append(kpi(key.removesuffix(" (%)"), text, unit))
    return (
        f'<div class="headline"><div class="position-name">{html.escape(name)}</div>'
        f"{kpi('Price', price, price_sub, featured=True)}"
        f'<div class="headline-row">{"".join(cells)}</div></div>'
    )


def amount(value: float, suffix: str) -> str:
    """An amount of money with a space between thousands: ``980 116 for the notional``."""
    return f"{spaced(value)} {suffix}"


def greek_cards(cards: Sequence[Card], notes: Sequence[str] = ()) -> str:
    """Each Greek in its own card: value, what it means, and remarks; then general notes."""
    blocks = []
    for c in cards:
        details = "".join(f'<p class="greek-detail">{md(d)}</p>' for d in c.details)
        blocks.append(
            f'<div class="greek-card"><div><span class="greek-title">{c.title}</span>'
            f'<span class="greek-subtitle">{c.subtitle}</span></div>'
            f'<div class="greek-value">{c.value}</div>'
            f'<p class="greek-headline">{md(c.headline)}</p>{details}</div>'
        )
    boxes = "".join(f'<div class="greek-note">{md(n)}</div>' for n in notes)
    return f'<div class="greek-grid">{"".join(blocks)}</div>{boxes}'


def bullets(lines: Sequence[str]) -> str:
    """Sentences in Markdown, as a list."""
    return '<ul class="reading">' + "".join(f"<li>{md(line)}</li>" for line in lines) + "</ul>"


def waiting(text: str) -> str:
    """What is being computed, in the place of what is coming."""
    return f'<div class="waiting"><span class="waiting-dot"></span>{html.escape(text)}</div>'
