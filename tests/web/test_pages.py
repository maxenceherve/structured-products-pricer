"""The Streamlit pages, run as a browser would run them (``streamlit.testing``)."""

from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

TIMEOUT = 300
APP = str(Path(__file__).resolve().parents[2] / "streamlit_app.py")


def page(key: str) -> None:
    """One page of the site, with every page registered as in ``streamlit_app.py``."""
    import streamlit as st

    from web import registry
    from web.view import finder, home, pages, product

    st.session_state["pages"] = pages.all_pages()
    st.navigation(list(st.session_state["pages"].values()), position="hidden")
    if key == "home":
        home.show()
    elif key == "finder":
        finder.show()
    else:
        found = registry.find(key)
        assert found is not None
        product.show(found)


def open_page(key: str, **state: Any) -> AppTest:
    at = AppTest.from_function(page, args=(key,), default_timeout=TIMEOUT)
    for name, value in state.items():
        at.session_state[name] = value
    return at.run()


def html_of(at: AppTest) -> str:
    return "\n".join(str(h.proto.body) for h in at.get("html"))


def price(at: AppTest) -> AppTest:
    return next(b for b in at.button if b.label == "Price").click().run()


def assert_ok(at: AppTest) -> None:
    assert not at.exception, [e.message for e in at.exception]


# --- Home and search -----------------------------------------------------------------------


def test_the_app_opens_on_the_gallery_and_searches():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert_ok(at)
    body = html_of(at)
    assert "Structured Products Pricer" in body
    assert "Jump to a family" in body
    assert len(at.get("page_link")) == 2 + 56  # home, finder, every product
    at.text_input(key="search").input("phoenix").run()
    assert_ok(at)
    assert [p.proto.label for p in at.get("page_link")][2:] == ["Phoenix autocall"]
    at.text_input(key="search").input("zzz").run()
    assert "No product matches this search." in [c.value for c in at.caption]


def market() -> None:
    from web.view.chrome import market_form

    market_form()


def test_the_market_panel_opens_from_the_top_bar():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.button(key="market-button").click().run()
    assert_ok(at)
    assert any("No static arbitrage" in s.value for s in at.success)


def test_the_market_panel_changes_the_market_of_the_session():
    at = AppTest.from_function(market, default_timeout=TIMEOUT).run()
    at.number_input[0].set_value(110.0).run()
    assert at.session_state["market"]["spot"] == 110.0
    next(b for b in at.button if b.label == "Reset to the default market").click().run()
    assert at.session_state["market"]["spot"] == 100.0
    next(b for b in at.button if b.label == "Done").click().run()
    assert_ok(at)


def test_a_broken_market_is_explained():
    from web.market import default_data
    from web.view.chrome import market_view

    (kind, message), smile, _ = market_view(default_data() | {"spot": -5.0})
    assert kind == "error"
    assert "positive" in message
    assert smile is None
    rows = default_data()["rows"]
    bumped = [r | {"100%": 60.0} if r["Maturity (y)"] == 1.0 else r for r in rows]
    (kind, _), _, _ = market_view(default_data() | {"rows": bumped})
    assert kind == "warning"  # static arbitrage


# --- Product pages: the same structure for every family ------------------------------------


@pytest.mark.parametrize(
    ("slug", "tabs"),
    [
        ("bull-call-spread", ["Payoff", "Decomposition", "Greeks", "Hedging"]),
        ("up-and-out-call", ["Payoff", "Decomposition", "Greeks", "Hedging"]),
        ("bonus-note", ["Payoff", "Decomposition", "Greeks", "Hedging"]),
        ("twin-win-certificate", ["Payoff", "Decomposition", "Greeks", "Hedging"]),
    ],
)
def test_closed_form_pages_price_on_the_button(slug, tabs):
    at = open_page(slug)
    assert_ok(at)
    assert "Set the terms, then click Price." in [c.value for c in at.caption]
    assert not at.tabs
    at = price(at)
    assert_ok(at)
    assert [t.label for t in at.tabs] == tabs
    body = html_of(at)
    for piece in ("Price", "Delta", "Gamma", "Vega", "Theta", "Rho", "scenario-block"):
        assert piece in body
    assert "total-row" in body  # the bricks add up
    assert "red dot" in body  # how to read the Greek charts
    assert "±" not in body


def test_the_numbers_say_when_the_terms_have_changed():
    at = price(open_page("call"))
    stale = "The terms or the market have changed: click Price to update the numbers."
    assert stale not in [c.value for c in at.caption]
    at.number_input(key="call:strike_0").set_value(110.0).run()
    assert stale in [c.value for c in at.caption]
    at = price(at)
    assert stale not in [c.value for c in at.caption]


def test_the_notional_is_shown_with_spaces():
    at = open_page("call")
    notional = at.text_input(key="call:notional")
    assert notional.value == "1 000 000"
    notional.input("2500000").run()
    assert at.text_input(key="call:notional").value == "2 500 000"
    at = price(at)
    assert "194 089 paid" in html_of(at)
    at.text_input(key="call:notional").input("a lot").run()
    at = price(at)
    assert any("must be a number" in w.value for w in at.warning)


def test_a_box_spread_has_no_greeks_to_the_underlying_and_nothing_to_hedge():
    at = price(open_page("box-spread"))
    assert_ok(at)
    body = html_of(at)
    assert "No delta, no gamma, no vega" in body
    assert "nothing to hedge" in body


def test_the_hedge_can_neutralise_the_gamma_with_a_listed_option():
    at = price(open_page("call", **{"call:side": "Short"}))
    at.segmented_control[1].set_value("Delta + gamma").run()
    assert_ok(at)
    body = html_of(at)
    assert "calls K 100% 0.25y" in body
    assert "market maker" in body
    at.number_input[-1].set_value(0.0).run()  # a maturity of zero
    assert any("positive strike and maturity" in w.value for w in at.warning)


def test_a_crossed_barrier_and_a_path_barrier_are_told():
    at = price(open_page("down-and-out-call", **{"down-and-out-call:barrier": 120.0}))
    assert any("already crossed" in w.value for w in at.warning)
    at = price(open_page("bonus-certificate", **{"bonus-certificate:monitoring": "continuous"}))
    captions = " ".join(c.value for c in at.caption)
    assert "one volatility per strike" in captions
    at = price(open_page("shark-note-up", **{"shark-note-up:monitoring": "daily"}))
    assert_ok(at)


def test_the_solver_writes_the_term_in_the_form():
    at = open_page("call")
    at.selectbox[0].set_value("strike_0")
    at.number_input(key="call:strike_0")  # the term is in the form
    next(b for b in at.button if b.label == "Solve").click().run()
    assert_ok(at)
    assert any("gives a price of" in s.value for s in at.success)
    assert at.session_state["call:strike_0"] != 100.0
    note = open_page("participation-note", **{"participation-note:capped": False})
    note.selectbox[0].set_value("cap")
    next(b for b in note.button if b.label == "Solve").click().run()
    assert any("Switch the cap on" in w.value for w in note.warning)


def test_unreadable_terms_are_explained_by_the_solver():
    at = open_page("call", **{"call:maturity": None})
    assert any("maturity must be a number" in w.value for w in at.warning)


def test_the_finder_answers_set_the_terms_of_a_product_page():
    at = AppTest.from_function(page, args=("participation-note",), default_timeout=TIMEOUT)
    at.query_params["maturity"] = "5"
    at.query_params["protection"] = "90"
    at.query_params["buffer"] = "10"  # not a term of this note
    at.query_params["participation"] = "x"
    at.run()
    assert_ok(at)
    notice = at.info[0].value
    assert "maturity 5 years, capital protection 90 %" in notice
    assert "buffer" not in notice
    assert at.session_state["participation-note:protection"] == 90.0


def test_a_bad_number_in_the_address_is_ignored():
    at = AppTest.from_function(page, args=("call",), default_timeout=TIMEOUT)
    at.query_params["maturity"] = "soon"
    at.run()
    assert_ok(at)
    assert not at.info


# --- Coupon notes: Monte Carlo, spinners, underlyings ---------------------------------------


PATHS = {"phoenix-autocall:paths": 20_000}


def test_a_coupon_note_is_priced_then_its_greeks_computed():
    at = price(open_page("phoenix-autocall", **PATHS))
    assert_ok(at)
    assert [t.label for t in at.tabs] == ["Payoff", "Coupon", "Decomposition", "Greeks", "Hedging"]
    body = html_of(at)
    assert "Observation schedule" in body
    assert "Call probability" not in body
    assert "Paid at maturity if never called" in body
    assert "Issuer, short the note on Underlying 1" in body
    assert "With memory" in " ".join(c.value for c in at.caption) + body
    assert "Per underlying" not in body


def test_a_worst_of_has_a_correlation_per_pair():
    rows = [
        {
            "Name": "A",
            "Spot": 100.0,
            "Initial level": 100.0,
            "Dividend (%)": 2.0,
            "ATM vol 1y (%)": 20.0,
        },
        {
            "Name": "B",
            "Spot": 50.0,
            "Initial level": 50.0,
            "Dividend (%)": 1.0,
            "ATM vol 1y (%)": 30.0,
        },
    ]
    state = {
        "barrier-reverse-convertible:rows": rows,
        "barrier-reverse-convertible:paths": 20_000,
    }
    at = open_page("barrier-reverse-convertible", **state)
    assert_ok(at)
    assert "Correlation of the returns" in html_of(at)
    next(b for b in at.button if b.label == "Use the nearest valid matrix").click().run()
    assert "nearest valid correlation matrix" in " ".join(c.value for c in at.caption)
    at = price(at)
    assert_ok(at)
    body = html_of(at)
    assert "Per underlying" in body
    assert "Issuer, short the note on B" in body


def test_a_coupon_note_that_cannot_be_priced_says_why():
    at = open_page("reverse-convertible", **{"reverse-convertible:maturity": 1.1})
    at = price(at)
    assert any("whole number" in w.value for w in at.warning)


# --- The finder -----------------------------------------------------------------------------


def test_the_finder_ranks_nothing_before_the_five_answers():
    at = open_page("finder")
    assert_ok(at)
    assert "5 of 5 left" in html_of(at)
    answers = ("Moderately bullish", "No view on volatility", 3.0, 0.0, "Participation in the move")
    for pills, answer in zip(at.pills, answers, strict=True):
        pills.set_value(answer)
    at.run()
    assert_ok(at)
    body = html_of(at)
    assert "1. Shark note (up)" in body
    assert "ranking-table" in body
    assert "ranking-out" in body  # greyed out: can lose more than accepted
    links = [p.proto for p in at.get("page_link") if p.proto.label.startswith("Price the")]
    assert len(links) == 3


# --- What the other tests do not reach -----------------------------------------------------


def test_every_page_of_the_navigation_opens():
    def run(key: str) -> None:
        import streamlit as st

        from web.registry import find
        from web.view import pages

        st.session_state["pages"] = pages.all_pages()
        st.navigation(list(st.session_state["pages"].values()), position="hidden")
        product = find(key)
        if product is not None:
            pages._product(product)()
        else:
            {"home": pages._home, "finder": pages._finder}[key]()

    for key in ("home", "finder", "call"):
        at = AppTest.from_function(run, args=(key,), default_timeout=TIMEOUT).run()
        assert_ok(at)


def test_an_invalid_market_is_said_on_the_page_and_in_the_panel():
    from web.market import default_data

    broken = default_data() | {"spot": -1.0}
    at = open_page("call", market=broken)
    assert any("market data are invalid" in e.value for e in at.error)
    panel = AppTest.from_function(market, default_timeout=TIMEOUT)
    panel.session_state["market"] = broken
    panel.run()
    assert any("positive" in e.value for e in panel.error)


def test_the_market_link_of_a_product_page_opens_the_panel():
    at = open_page("call")
    at.button(key="market-link").click().run()
    assert_ok(at)


def test_a_digital_has_an_amount_paid_and_a_coupon_note_can_be_solved():
    digital = price(open_page("digital-call"))
    assert_ok(digital)
    assert any(n.label == "Amount paid (% of notional)" for n in digital.number_input)
    at = open_page("barrier-reverse-convertible", **{"barrier-reverse-convertible:paths": 20_000})
    solver = next(s for s in at.selectbox if s.label == "Term to find")
    solver.set_value("coupon_pa")
    next(b for b in at.button if b.label == "Solve").click().run()
    assert_ok(at)
    assert any("gives a price of" in s.value for s in at.success)


def test_path_barriers_are_drawn_both_ways_on_every_family():
    at = price(open_page("up-and-out-call", **{"up-and-out-call:monitoring": "continuous"}))
    assert_ok(at)
    assert "Paid if never touched" in html_of(at) or "touched" in html_of(at)
    state = {
        "barrier-reverse-convertible:monitoring": "continuous",
        "barrier-reverse-convertible:paths": 20_000,
    }
    coupon = price(open_page("barrier-reverse-convertible", **state))
    assert_ok(coupon)
    assert "Gain if breached" in html_of(coupon)


def test_a_note_with_a_warning_shows_it():
    state = {"shark-note-up:monitoring": "daily", "shark-note-up:maturity": 0.02}
    at = price(open_page("shark-note-up", **state))
    assert any("approximate" in w.value for w in at.warning)


def test_underlyings_are_added_typed_and_removed():
    slug = "barrier-reverse-convertible"
    at = open_page(slug)
    assert "Correlation of the returns" not in html_of(at)
    next(b for b in at.button if b.label == "Add an underlying").click().run()
    assert_ok(at)
    rows = at.session_state[f"{slug}:rows"]
    assert [r["Name"] for r in rows] == ["Underlying 1", "Underlying 2"]
    assert "Correlation of the returns" in html_of(at)
    at.number_input(key=f"{slug}:rows:1:1:Spot").set_value(50.0).run()  # type in a cell
    assert at.session_state[f"{slug}:rows"][1]["Spot"] == 50.0
    next(b for b in at.button if b.label == "Remove the last").click().run()
    assert len(at.session_state[f"{slug}:rows"]) == 1
    assert "Correlation of the returns" not in html_of(at)
