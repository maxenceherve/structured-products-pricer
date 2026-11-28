"""A product page, the same for every product: the terms on the left, the results on the right.

Nothing is computed before the Price button. The results then show in the same tabs for every
product: Payoff, Decomposition, Greeks and Hedging (and Coupon, the dates of a coupon note).
Options and notes are priced in closed form; coupon notes by Monte Carlo, with a spinner while
the price, then the Greeks, are computed.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import streamlit as st

from spricer.greeks_lab import greeks_at
from spricer.monitoring import Monitoring
from spricer.products.notes import LevelKind
from spricer.products.participation import SHARK_WARRANTS
from web import coupons, explain, figures, hedge, html, notes, solving
from web.coupons import (
    brick_rows,
    coupon_spec,
    greeks_now,
    schedule_rows,
    setup_coupon,
)
from web.market import MarketData
from web.notes import decomposition as note_bricks
from web.notes import desk_greeks, note_spec, spot_profile
from web.options import Position, display_greeks, setup_of
from web.options import decomposition as option_bricks
from web.registry import Product
from web.scenarios import (
    coupon_breakevens,
    coupon_scenarios,
    note_breakevens,
    note_scenarios,
    option_breakevens,
    option_scenarios,
)
from web.view import chrome, terms
from web.view.state import coupon_greeks, coupon_price, coupon_profile, market_data

NOT_PRICED = "Set the terms, then click Price."
STALE = "The terms or the market have changed: click Price to update the numbers."
PRICING = "Pricing the product..."
COMPUTING = "Computing the Greeks..."
DRAWING = "Drawing the charts of the Greeks..."
SPOTS_PCT = np.linspace(50.0, 150.0, 201)
GREEK_PERF = np.linspace(40.0, 180.0, 141)
CONFIG = {"displaylogo": False}  # our own chart style, not Streamlit's
PREFILL = {"maturity": "maturity", "protection": "capital protection", "buffer": "buffer level"}


def family_of(product: Product) -> str:
    """How a product is priced: "option", "note" (closed forms) or "coupon" (Monte Carlo)."""
    if setup_of(product) is not None:
        return "option"
    return "note" if note_spec(product) is not None else "coupon"


def show(product: Product) -> None:
    """The page of a product."""
    family = family_of(product)
    with st.container(key=f"page-{product.slug}"):
        st.html(
            f'<nav class="crumbs"><span>{product.family}</span> / <span>{product.name}</span></nav>'
            f'<h1 class="product-title">{product.name}</h1>'
            f'<p class="product-description">{description(product)}</p>'
        )
        chrome.market_strip()
        # a term found by the solver goes in its input before the form is drawn
        solved = st.session_state.pop(f"{product.slug}:solved-term", None)
        if solved is not None:
            st.session_state[terms.key_of(product, solved[0])] = solved[1]
        prefilled = apply_prefill(product)
        if prefilled:
            st.info("Set from your answers in the finder: " + prefilled + ". Change them freely.")
        left, right = st.columns([4, 8], gap="large")
        with left, st.container(key="terms-card"):
            st.markdown("##### Terms")
            inputs = form(product, family)
            priced = price_button(product, inputs)
            solver(product, family, inputs)
        with right:
            if priced is None:
                st.caption(NOT_PRICED)
            elif family == "coupon":
                coupon_results(priced)
            else:
                closed_form_results(priced)


def description(product: Product) -> str:
    """One sentence on what the product is for."""
    setup = setup_of(product)
    if setup is not None:
        return setup.description
    spec = note_spec(product) or coupon_spec(product)
    assert spec is not None  # every product of the gallery is one of the three families
    return spec.description


def form(product: Product, family: str) -> dict[str, Any]:
    """The terms form of the product's family."""
    if family == "option":
        setup = setup_of(product)
        assert setup is not None
        return terms.option_form(product, setup)
    if family == "note":
        spec = note_spec(product)
        assert spec is not None
        return terms.note_form(product, spec)
    coupon = coupon_spec(product)
    assert coupon is not None
    return terms.coupon_form(product, coupon)


def default_terms(product: Product) -> dict[str, Any]:
    """The terms of a new page of this product."""
    setup = setup_of(product)
    if setup is not None:
        return setup.default_terms()
    spec = note_spec(product)
    if spec is not None:
        return notes.default_terms(spec)
    coupon = coupon_spec(product)
    assert coupon is not None
    return coupons.default_terms(coupon)


def apply_prefill(product: Product) -> str:
    """Terms the finder passed in the address (maturity, protection...): set them, say which.

    Only the terms the product has are set.
    """
    applied = []
    known = default_terms(product)
    for term, name in PREFILL.items():
        value = st.query_params.get(term)
        if value is None or term not in known:
            continue
        try:
            number = float(value)
        except ValueError:
            continue
        st.session_state[terms.key_of(product, term)] = number
        unit = " years" if term == "maturity" else " %"
        applied.append(f"{name} {number:g}{unit}")
    st.query_params.clear()
    return ", ".join(applied)


# --- Price, and whether the numbers are still those of the form --------------------------------


def price_button(product: Product, inputs: dict[str, Any]) -> dict[str, Any] | None:
    """The Price button; returns what was last priced on this page (None before)."""
    key = f"{product.slug}:priced"
    current = inputs | {"market": copy.deepcopy(market_data())}
    if st.button("Price", type="primary", icon=":material/calculate:", width="stretch"):
        st.session_state[key] = current
        st.session_state["scroll-to-results"] = True
    priced: dict[str, Any] | None = st.session_state.get(key)
    if priced is not None and priced != current:
        st.caption(STALE)
    return priced


def solver(product: Product, family: str, inputs: dict[str, Any]) -> None:
    """Find the value of one term that gives a target price; it is written in the form."""
    with st.expander("Solver: find a term for a target price"):
        st.caption("The value of one term that gives a target price, the other terms fixed.")
        try:
            item = _solvable(family, inputs)
        except ValueError as exc:
            st.warning(str(exc))
            return
        names = solving.solvable_terms(item)
        left, right = st.columns(2)
        key = str(left.selectbox("Term to find", list(names), format_func=lambda k: names[k]))
        target = right.number_input(
            "Target price (%)", value=98.0 if family != "option" else 5.0, step=0.25
        )
        message = f"{product.slug}:solved"
        if st.button("Solve", icon=":material/target:", width="stretch"):
            try:
                if family == "coupon":
                    found = solving.solve_coupon(
                        item, _basket(inputs), key, target, inputs["paths"]
                    )
                else:
                    found = solving.solve(item, inputs["terms"], key, target)
            except ValueError as exc:
                st.warning(str(exc))
                return
            st.session_state[f"{product.slug}:solved-term"] = (key, found.value)
            st.session_state[message] = found.message()
            st.rerun()
        if message in st.session_state:
            st.success(st.session_state.pop(message))


def _solvable(family: str, inputs: dict[str, Any]) -> Any:
    if family == "coupon":
        found, _ = setup_coupon(inputs, inputs["rows"], inputs["corr"], market_data())
        return found
    return hedge.resolve(inputs, market_data())


def _basket(inputs: dict[str, Any]) -> Any:
    return setup_coupon(inputs, inputs["rows"], inputs["corr"], market_data())[1]


# --- The results: the same blocks for every family -------------------------------------------


def headline_html(name: str, price: float, sub: str, greeks: dict[str, Any] | None) -> str:
    """The price and the five Greeks at the top of the results."""
    return html.headline(name, f"{price:.2f} %", sub, greeks)


def scroll_to_results() -> None:
    """After Price, bring the numbers into view when the form has pushed them off the screen."""
    if st.session_state.pop("scroll-to-results", False):
        st.html(
            """<script>
            const numbers = document.querySelector('.headline');
            if (numbers) {
              const top = numbers.getBoundingClientRect().top;
              if (top < 0 || top > 0.6 * window.innerHeight) {
                numbers.scrollIntoView({behavior: "smooth", block: "start"});
              }
            }
            </script>""",
            unsafe_allow_javascript=True,
        )


def payoff_tab(
    figure: Any, title: str, level_label: str, scenario: Any, points: Any, notes: list[str]
) -> None:
    """The payoff chart, then what is paid at a few final levels, centred under it."""
    levels, rows = scenario
    st.plotly_chart(figure, config=CONFIG, theme=None, key="payoff-chart")
    table = html.scenario_table(level_label, levels, rows, points)
    st.html(html.scenario_block(title, table, notes))


def decomposition_tab(figure: Any, rows: list[dict[str, Any]]) -> None:
    """The payoff again, then its bricks: price and Greeks."""
    st.plotly_chart(figure, config=CONFIG, theme=None, key="decomposition-chart")
    st.html(html.bricks_table(rows))


def greeks_tab(cards: Any, figure: Any, notes: list[str]) -> None:
    """Each Greek explained, its curve against the underlying, and how to read the curves."""
    st.html(html.greek_cards(*cards))
    st.plotly_chart(figure, config=CONFIG, theme=None, key="greeks-chart")
    st.html(html.bullets(notes))


@st.fragment
def hedging_tab(subjects: list[hedge.Subject]) -> None:
    """Shares for the delta, a listed option first for the gamma; only this tab reruns."""
    target = st.segmented_control(
        "Neutralise", hedge.HEDGES, default=hedge.HEDGES[0], required=True
    )
    option = None
    if target == hedge.HEDGES[1]:
        kind, strike, maturity = st.columns(3)
        option = (
            kind.selectbox("Hedging option", ["call", "put"], format_func=str.capitalize),
            strike.number_input("Strike (% of spot)", value=100.0, step=5.0),
            maturity.number_input("Maturity (years)", value=0.25, step=0.25),
        )
    for subject in subjects:
        try:
            found = hedge.hedge_of(subject, option)
        except ValueError as exc:
            st.warning(str(exc))
            return
        rows = [
            [
                f'<span class="{html.side_class(r.name)}">{r.name}</span>',
                html.number(r.delta, 2),
                html.number(r.gamma, 2),
                html.number(r.vega, 3),
            ]
            for r in hedge.hedge_rows(subject, found)
        ]
        st.html(html.table(["", "Delta (%)", "Gamma (%)", "Vega (%)"], rows, total=True))
        st.html(html.bullets(explain.static_reading(found, round(subject.units), subject.short)))


def closed_form_results(priced: dict[str, Any]) -> None:
    """Options and notes: every number from the closed forms of their bricks."""
    market: MarketData = priced["market"]
    try:
        item = hedge.resolve(priced, market)
    except ValueError as exc:
        st.warning(str(exc))
        return
    if isinstance(item, Position):
        price = item.price_pct()
        premium = price / 100.0 * item.notional
        sub = html.amount(abs(premium), "paid" if premium >= 0 else "received")
        st.html(headline_html(item.name, price, sub, display_greeks(item.strategy, item.market)))
        if item.barrier_crossed:
            st.warning(
                "The barrier is already crossed at today's spot: a knock-out option is dead, a "
                "knock-in option is a vanilla. Move the barrier to the other side of 100 %."
            )
    else:
        price = item.value()
        sub = html.amount(price / 100.0 * item.notional, "for the notional")
        greeks = desk_greeks(item.greeks(), item.market.spot)
        st.html(headline_html(f"Holder of the {item.note.name.lower()}", price, sub, greeks))
        if item.monitoring is not Monitoring.EUROPEAN:
            st.caption(
                "Barrier observed along the path: the closed form reads one volatility per strike."
            )
        if item.warning():
            st.warning(item.warning())
    scroll_to_results()
    tab_payoff, tab_bricks, tab_greeks, tab_hedging = st.tabs(
        ["Payoff", "Decomposition", "Greeks", "Hedging"]
    )
    if isinstance(item, Position):
        figure = figures.option_payoff_figure(item)
        points = option_breakevens(item)
        notes = (
            []
            if points
            else [
                "No breakeven: the gain keeps one sign, or stays at zero, wherever the spot ends."
            ]
        )
        notes.append(
            "In % of the notional, against the underlying's final level in % of today's spot; "
            "the gain is on the price of the position today."
        )
        with tab_payoff:
            payoff_tab(
                figure,
                "Paid at maturity",
                "Underlying at maturity",
                option_scenarios(item),
                points,
                notes,
            )
        with tab_bricks:
            decomposition_tab(figure, option_bricks(item))
        levels = dict(zip(item.setup.strike_labels, item.strikes_pct, strict=True))
        if item.barrier_pct is not None:
            levels["Barrier"] = item.barrier_pct
        profile = greeks_at(item.strategy, item.market, SPOTS_PCT / 100.0 * item.market.spot)
        cards = explain.greek_cards(
            "position",
            display_greeks(item.strategy, item.market),
            SPOTS_PCT,
            profile,
            levels,
            "today's spot",
        )
        curve = figures.greeks_figure(
            SPOTS_PCT, profile, 100.0, list(levels.values()), "Underlying (% of today's spot)"
        )
    else:
        figure = figures.note_payoff_figure(
            item.note, item.performance_pct, underlying=item.spec not in SHARK_WARRANTS
        )
        notes = [
            "In % of the notional, against the underlying's final level in % of its initial "
            "level; the gain is on the price of the note today."
        ]
        if item.monitoring is not Monitoring.EUROPEAN:
            notes.append(
                "The barrier is observed along the path: the chart shows the payoff when it was "
                "never touched before maturity; once touched, the note pays as written for a "
                "breached barrier whatever the final level."
            )
        with tab_payoff:
            payoff_tab(
                figure,
                "Paid at maturity",
                "Underlying at maturity",
                note_scenarios(item),
                note_breakevens(item),
                notes,
            )
        with tab_bricks:
            decomposition_tab(figure, note_bricks(item))
        today = item.performance_pct
        perf = np.union1d(GREEK_PERF, [round(today, 6)])
        profile = spot_profile(item, perf)
        levels = {
            lv.name: lv.value_pct for lv in item.note.levels if lv.kind is LevelKind.PERFORMANCE
        }
        cards = explain.greek_cards(
            "note",
            desk_greeks(item.greeks(), item.market.spot),
            perf,
            profile,
            levels,
            "the initial level",
        )
        curve = figures.greeks_figure(
            perf, profile, today, list(levels.values()), "Underlying (% of initial level)"
        )
    with tab_greeks:
        greeks_tab(cards, curve, list(figures.GREEKS_NOTES))
    with tab_hedging:
        hedging_tab([hedge.subject_of(item)])


def coupon_results(priced: dict[str, Any]) -> None:
    """Coupon notes: the Monte Carlo price first, then the Greeks, then their curves."""
    market: MarketData = priced["market"]
    try:
        found, basket = setup_coupon(priced, priced["rows"], priced["corr"], market)
    except ValueError as exc:
        st.warning(str(exc))
        return
    note = found.note
    with st.spinner(PRICING):
        result = coupon_price(priced)
    price = result["total"][0]
    name = f"Holder of the {note.name.lower()}"
    sub = html.amount(price / 100.0 * found.notional, "for the notional")
    top = st.empty()
    top.html(headline_html(name, price, sub, None))
    scroll_to_results()
    tab_payoff, tab_coupon, tab_bricks, tab_greeks, tab_hedging = st.tabs(
        ["Payoff", "Coupon", "Decomposition", "Greeks", "Hedging"]
    )
    figure = figures.coupon_payoff_figure(note, basket.today_worst_pct())
    notes = [
        "Without a call the note ends at maturity: the chart shows the capital paid back, "
        "against the worst performance of the underlyings, and the table adds the final coupon. "
        "Coupons paid before maturity are not shown; the gain counts those that are certain, "
        "not those that depend on the underlying."
    ]
    if note.memory:
        notes.append(
            "With memory, the coupons missed before maturity are paid on top of the final coupon "
            "of the table when the coupon condition holds."
        )
    with tab_payoff:
        payoff_tab(
            figure,
            "Paid at maturity if never called",
            "Worst performance",
            coupon_scenarios(note, price),
            coupon_breakevens(note, price),
            notes,
        )
    with tab_coupon:
        body = [
            [f"{t:.2f}", f"{c:.2f}", f"{cl:g}", "" if a is None else f"{a:g}"]
            for t, c, cl, a in schedule_rows(note)
        ]
        header = ["Date (years)", "Coupon (%)", "Coupon barrier (%)", "Autocall barrier (%)"]
        st.html("<h6>Observation schedule</h6>" + html.table(header, body))
    slots = [tab.empty() for tab in (tab_bricks, tab_greeks, tab_hedging)]
    for slot in slots:
        slot.html(html.waiting(COMPUTING))
    with top.container(), st.spinner(COMPUTING):
        st.html(headline_html(name, price, sub, None))
        computed = coupon_greeks(priced)
    now = greeks_now(computed)
    top.html(headline_html(name, price, sub, now))
    with slots[0].container():
        decomposition_tab(figure, brick_rows(note, result, computed))
    with slots[2].container():
        hedging_tab(hedge.coupon_subjects(computed, market))
    with slots[1].container():
        assets = computed["assets"]
        if len(assets) > 1:
            rows = [
                [
                    a["name"],
                    html.number(a["delta"], 2),
                    html.number(a["gamma"], 2),
                    html.number(a["vega"], 3),
                ]
                for a in assets
            ]
            st.html(
                "<h6>Per underlying</h6>"
                + html.table(["Underlying", "Delta (%)", "Gamma (%)", "Vega (%)"], rows)
            )
        with st.spinner(DRAWING):
            drawn = coupon_profile(priced)
        x = np.array(drawn["levels"])
        curves = {k: np.array(v) for k, v in drawn["profile"].items()}
        levels = {lv.name: lv.value_pct for lv in note.levels}
        cards = explain.greek_cards(
            "note", now, x, curves, levels, "today's level of the underlyings", noisy=True
        )
        curve = figures.greeks_figure(
            x,
            curves,
            drawn["today"],
            list(levels.values()),
            "Worst performance today (% of initial level)",
        )
        greeks_tab(
            cards,
            curve,
            [
                *figures.GREEKS_NOTES,
                "With several underlyings, the curves move **all of them together**.",
                "Each Greek is the change of the Monte Carlo price when the market is bumped, on "
                "the same paths.",
            ],
        )
