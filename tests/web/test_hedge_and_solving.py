"""The hedging tab and the solver: the same logic for every product page."""

import pytest

from spricer.market import Basket
from spricer.mc.greeks import coupon_note_greeks
from web import hedge, solving
from web.coupons import CATALOG as COUPONS
from web.coupons import build_coupon, default_underlyings, greeks_json
from web.coupons import default_terms as coupon_terms
from web.explain import static_reading
from web.market import default_data, market_from_data
from web.notes import CATALOG as NOTES
from web.notes import NotePosition, build_note
from web.notes import default_terms as note_terms
from web.options import Position, build_position, setup_of
from web.registry import find


def option(slug: str, **terms):
    product = find(slug)
    assert product is not None
    setup = setup_of(product)
    assert setup is not None
    chosen = setup.default_terms() | terms
    store = {"slug": slug, "terms": chosen}
    return store, build_position(setup, chosen, market_from_data(default_data()))


def note(name: str, **terms):
    spec = NOTES[name]
    chosen = note_terms(spec) | terms
    store = {"slug": find_slug(name), "terms": chosen}
    return store, build_note(spec, chosen, market_from_data(default_data()))


def find_slug(name: str) -> str:
    from web.registry import slugify

    return slugify(name)


# --- What the page hedges --------------------------------------------------------------------


def test_resolve_builds_the_product_of_the_terms():
    store, position = option("call")
    found = hedge.resolve(store, default_data())
    assert isinstance(found, Position)
    assert found.price_pct() == pytest.approx(position.price_pct())
    note_store, _ = note("Bonus note")
    bonus = hedge.resolve(note_store, default_data())
    assert isinstance(bonus, NotePosition)
    assert bonus.note.name == "Bonus note"


@pytest.mark.parametrize(
    ("store", "data", "message"),
    [
        (None, default_data(), "Set the terms"),
        ({"slug": "nothing", "terms": {}}, default_data(), "no product"),
        ({"slug": "phoenix-autocall", "terms": {}}, default_data(), "no product"),
        ({"slug": "call", "terms": {}}, default_data() | {"spot": -1}, "market data"),
    ],
)
def test_resolve_explains_what_cannot_be_priced(store, data, message):
    with pytest.raises(ValueError, match=message):
        hedge.resolve(store, data)


def test_a_delta_hedge_buys_the_shares_of_the_delta():
    _, position = option("call", notional=2_000_000.0)
    subject = hedge.subject_of(position)
    assert subject.hedged == "Position: Long call"
    rows = hedge.hedge_rows(subject, hedge.hedge_of(subject, None))
    assert [r.name.split()[0] for r in rows] == ["Position:", "Sell", "Total"]
    assert rows[-1].delta == pytest.approx(0.0, abs=1e-9)
    gamma = hedge.hedge_rows(subject, hedge.hedge_of(subject, ("put", 100.0, 0.5)))
    assert gamma[-1].gamma == pytest.approx(0.0, abs=1e-9)
    assert any("puts K 100% 0.5y" in r.name for r in gamma)


def test_the_issuer_hedges_the_note_it_sold():
    _, position = note("Participation note")
    subject = hedge.subject_of(position)
    assert subject.hedged == "Issuer, short the participation note"
    assert subject.short
    assert float(subject.greeks.delta) == pytest.approx(-float(position.greeks().delta))


def test_nothing_to_trade_on_a_box_spread():
    _, position = option("box-spread")
    subject = hedge.subject_of(position)
    found = hedge.hedge_of(subject, None)
    assert [r.name for r in hedge.hedge_rows(subject, found)] == [
        "Position: Long box spread",
        "Total",
    ]
    assert "nothing to hedge" in static_reading(found, round(subject.units), short=False)[0]


def test_the_hedging_option_needs_a_strike_and_a_maturity():
    _, position = option("call")
    subject = hedge.subject_of(position)
    with pytest.raises(ValueError, match="positive strike"):
        hedge.hedge_of(subject, ("call", 0.0, 1.0))


def test_the_issuer_of_a_coupon_note_hedges_each_underlying():
    data = default_data()
    rows = default_underlyings(data)
    rows = [rows[0], rows[0] | {"Name": "Underlying 2"}]
    terms = build_coupon(COUPONS["Phoenix autocall"], coupon_terms(COUPONS["Phoenix autocall"]))
    from web.coupons import basket_of

    basket = basket_of(rows, None if len(rows) < 2 else _corr(rows), data)
    greeks = greeks_json(coupon_note_greeks(terms.note, basket, n_paths=2_000), basket, rows, 1e6)
    subjects = hedge.coupon_subjects(greeks, data)
    assert [s.hedged for s in subjects] == [
        "Issuer, short the note on Underlying 1",
        "Issuer, short the note on Underlying 2",
    ]
    assert subjects[0].units == pytest.approx(1e4)  # lots of 100 of notional


def _corr(rows):
    from web.coupons import correlation_rows

    return correlation_rows([r["Name"] for r in rows], None)


# --- The solver ------------------------------------------------------------------------------


def test_the_solver_finds_a_strike_a_maturity_and_a_spread():
    store, position = option("call")
    found = solving.solve(position, store["terms"], "strike_0", 5.0)
    assert found.price == pytest.approx(5.0, abs=0.05)
    assert found.label == "Call strike"
    assert "gives a price of" in found.message()
    note_store, bonus = note("Bonus note")
    assert solving.solve(bonus, note_store["terms"], "bonus", 99.0).price == pytest.approx(
        99.0, abs=0.05
    )
    assert solving.solve(bonus, note_store["terms"], "maturity", 99.0).unit == " years"
    assert solving.solve(bonus, note_store["terms"], "spread_bp", 95.0).unit == " bp"


def test_the_solver_refuses_what_it_cannot_solve():
    store, position = option("call")
    with pytest.raises(ValueError, match="cannot be solved"):
        solving.solve(position, store["terms"], "nothing", 5.0)
    capped_off, participation = note("Participation note", capped=False)
    with pytest.raises(ValueError, match="Switch the cap"):
        solving.solve(participation, capped_off["terms"], "cap", 98.0)


def test_the_terms_offered_depend_on_the_product():
    _, digital = option("digital-call")
    assert "payout" in solving.solvable_terms(digital)
    _, barrier = option("up-and-out-call")
    assert "barrier" in solving.solvable_terms(barrier)
    terms = build_coupon(COUPONS["Phoenix autocall"], coupon_terms(COUPONS["Phoenix autocall"]))
    assert "coupon_pa" in solving.solvable_terms(terms)
    assert "memory" not in solving.solvable_terms(terms)


def test_the_solver_prices_a_coupon_note_on_one_set_of_paths():
    data = default_data()
    spec = COUPONS["Barrier reverse convertible"]
    terms = build_coupon(spec, coupon_terms(spec))
    basket = Basket.single(market_from_data(data))
    found = solving.solve_coupon(terms, basket, "coupon_pa", 99.0, 4_000)
    assert found.price == pytest.approx(99.0, abs=0.3)
    assert solving.solve_coupon(terms, basket, "spread_bp", 97.0, 4_000).unit == " bp"
    with pytest.raises(ValueError, match="cannot be solved"):
        solving.solve_coupon(terms, basket, "maturity", 97.0, 4_000)
