"""HTML pieces: numbers, tables, the headline and the Greek cards, the same on every page."""

import math

from web import html
from web.explain import Card


def test_numbers_are_signed_and_red_when_negative():
    assert html.number(1.234, 2) == "+1.23"
    assert html.number(-1.234, 2) == '<span class="neg">-1.23</span>'
    assert html.number(0.001, 2) == "0.00"  # zero within rounding
    assert html.number(5.0, 1, signed=False) == "5.0"
    assert html.md("a **b** <c>") == "a <b>b</b> &lt;c&gt;"
    assert html.amount(980116.4, "for the notional") == "980 116 for the notional"


def test_sides_are_coloured():
    assert html.side_class("Long call") == "pos fw-semibold"
    assert html.side_class("Buy 3 shares") == "pos fw-semibold"
    assert html.side_class("Sell 2 calls") == "neg fw-semibold"
    assert html.side_class("Total") == "fw-bold"


def test_tables_underline_the_total_and_style_rows():
    out = html.table(["a", "b"], [["1", "2"], ["3", "4"]], total=True, compact=True)
    assert 'class="result-table compact-table"' in out
    assert '<tr class="total-row"><td>3</td>' in out
    greyed = html.table(["a"], [["1"], ["2"]], row_classes=["", "ranking-out"], kind="ranking")
    assert '<tr class="ranking-out"><td>2</td>' in greyed
    assert 'class="result-table ranking"' in greyed


def test_the_bricks_table_is_the_same_for_every_product():
    greeks = dict.fromkeys(html.GREEK_CELLS, 1.0)
    one = {"Brick": "Long call", "Terms": "K 100%", "Price (%)": 5.0, **greeks}
    alone = html.bricks_table([one])
    assert "total-row" not in alone
    assert "compact-table" in alone
    both = html.bricks_table([one, one | {"Brick": "Total", "Rho (%)": None}])
    assert "total-row" in both
    assert "+5.00" in both  # prices with two decimals
    assert "+1.0000" in both  # theta and rho with four


def test_the_scenario_table_marks_today_the_gains_and_the_breakevens():
    rows = [("Paid at maturity", [90.0, math.nan]), ("Gain on the price paid", [-1.0, 2.0])]
    out = html.scenario_table("Underlying at maturity", [90.0, 100.0], rows, [95.5])
    assert '<tr class="scenario-today">' in out
    assert "n/a" in out
    assert '<span class="neg">-1.00</span>' in out
    assert "95.5 %" in out
    assert "Breakeven" not in html.scenario_table("x", [100.0], [("Paid", [1.0])])
    block = html.scenario_block("Paid at maturity", out, ["In % of the notional."])
    assert block.startswith('<div class="scenario-block"><h6>Paid at maturity</h6>')
    assert "In % of the notional." in block


def test_the_headline_is_the_same_for_every_product():
    greeks = dict.fromkeys(html.GREEK_CELLS, 1.0)
    out = html.headline("Long call", "7.76 %", "77 635 paid", greeks)
    for piece in ("Long call", "Price", "Delta", "Gamma", "Vega", "Theta", "Rho", "+1.00 %"):
        assert piece in out
    assert "±" not in out
    assert out.count('class="kpi"') == 5
    assert "..." in html.headline("N", "1 %", "s", None)  # the Greeks are being computed
    assert "n/a" in html.headline("N", "1 %", "s", greeks | {"Theta (%)": None})


def test_greek_cards_notes_bullets_and_waiting():
    card = Card("Delta", "exposure", "+1.00 %", "It **gains**.", ("A detail.",))
    out = html.greek_cards([card], ["**No delta**: nothing moves."])
    assert "<b>gains</b>" in out
    assert "A detail." in out
    assert '<div class="greek-note"><b>No delta</b>' in out
    assert html.bullets(["one **two**"]) == '<ul class="reading"><li>one <b>two</b></li></ul>'
    assert "Computing the Greeks..." in html.waiting("Computing the Greeks...")
