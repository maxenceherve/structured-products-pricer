"""Coupon note pages: terms, underlyings, correlation, Monte Carlo results, solver."""

import numpy as np
import pytest

from web import registry
from web.coupons import (
    CATALOG,
    MAX_UNDERLYINGS,
    add_underlying,
    basket_of,
    brick_rows,
    build_coupon,
    correlation_matrix,
    correlation_rows,
    default_terms,
    default_underlyings,
    nearest_rows,
    underlying_market,
)
from web.market import default_data

N = 2_000  # paths: enough to exercise the pages


def store(name: str, **terms):
    return {"slug": registry.slugify(name), "terms": default_terms(CATALOG[name]) | terms}


def two_underlyings():
    data = default_data()
    rows = add_underlying(default_underlyings(data), data)
    rows[1]["ATM vol 1y (%)"] = 30.0
    return rows, correlation_rows([r["Name"] for r in rows], None)


ONE = default_underlyings(default_data())


# --- Model -------------------------------------------------------------------------------------


def test_terms_build_the_note():
    terms = build_coupon(
        CATALOG["Phoenix autocall"],
        store(
            "Phoenix autocall",
            frequency="Monthly",
            monitoring="daily",
            memory=True,
        )["terms"],
    )
    assert terms.frequency == 12
    assert terms.note.monitoring.name == "DISCRETE"
    assert terms.note.memory
    assert terms.build({**terms.values, "coupon_pa": 4.0}).observations[0].coupon == pytest.approx(
        4.0 / 12
    )
    rc = build_coupon(
        CATALOG["Reverse convertible"],
        store("Reverse convertible", monitoring="continuous")["terms"],
    )
    assert rc.monitoring.name == "EUROPEAN"  # no barrier to observe


@pytest.mark.parametrize(
    ("terms", "message"),
    [
        ({"maturity": None}, "maturity must be a number"),
        ({"issue_price": 0.0}, "issue price must be positive"),
        ({"spread_bp": -1.0}, "funding spread must be non-negative"),
        ({"coupon_pa": "x"}, "Coupon"),
    ],
)
def test_invalid_terms_are_explained(terms, message):
    with pytest.raises(ValueError, match=message):
        build_coupon(CATALOG["Phoenix autocall"], store("Phoenix autocall", **terms)["terms"])


def test_underlyings_and_their_markets():
    data = default_data()
    rows = default_underlyings(data)
    assert rows[0]["Spot"] == 100.0
    for _ in range(MAX_UNDERLYINGS + 2):
        rows = add_underlying(rows, data)
    assert len(rows) == MAX_UNDERLYINGS
    assert len({r["Name"] for r in rows}) == MAX_UNDERLYINGS
    renamed = [rows[0] | {"Name": "Underlying 2"}]
    assert add_underlying(renamed, data)[1]["Name"] == "Underlying 3"
    market = underlying_market(rows[0] | {"ATM vol 1y (%)": 30.0, "Spot": 50.0}, data)
    assert float(market.vol.vol(50.0, 1.0)) == pytest.approx(0.30, abs=1e-6)
    assert market.spot == 50.0
    with pytest.raises(ValueError, match="needs a spot"):
        underlying_market({"Spot": None}, data)
    with pytest.raises(ValueError, match="positive"):
        underlying_market(rows[0] | {"Spot": 0.0}, data)
    bad_market = default_data() | {"spot": -1.0}
    assert default_underlyings(bad_market)[0]["ATM vol 1y (%)"] == 20.0


def test_correlation_grid():
    rows = correlation_rows(["A", "B"], None)
    assert rows == [{"Name": "A", "A": 1.0, "B": 0.6}, {"Name": "B", "A": 0.6, "B": 1.0}]
    kept = correlation_rows(["A", "B", "C"], [{"Name": "A", "A": 1.0, "B": 0.1}])
    assert kept[0]["B"] == 0.1
    assert kept[0]["C"] == 0.6
    with pytest.raises(ValueError, match="number"):
        correlation_matrix(["A", "B"], [{"Name": "A", "A": 1.0, "B": "x"}, {"Name": "B"}])
    bad = correlation_rows(["A", "B", "C"], None)
    bad[0]["B"] = bad[1]["A"] = 0.99
    bad[0]["C"] = bad[2]["A"] = 0.99
    bad[1]["C"] = bad[2]["B"] = -0.99
    fixed = nearest_rows(["A", "B", "C"], bad)
    assert np.all(np.linalg.eigvalsh(correlation_matrix(["A", "B", "C"], fixed)) > -1e-6)


@pytest.mark.parametrize(
    ("rows", "corr", "message"),
    [
        ([], None, "at least one"),
        (ONE * (MAX_UNDERLYINGS + 1), None, "At most"),
        (ONE * 2, None, "distinct names"),
        ([ONE[0] | {"Initial level": None}], None, "initial level"),
    ],
)
def test_invalid_baskets_are_explained(rows, corr, message):
    with pytest.raises(ValueError, match=message):
        basket_of(rows, corr, default_data())


def test_a_worst_of_needs_a_valid_correlation():
    rows, corr = two_underlyings()
    assert basket_of(rows, corr, default_data()).size == 2
    corr[0]["Underlying 2"] = 1.5
    with pytest.raises(ValueError, match="between -1 and 1"):
        basket_of(rows, corr, default_data())


# --- Grids -------------------------------------------------------------------------------------


# --- Pricing and tabs --------------------------------------------------------------------------


def test_bricks_add_up_to_the_note():
    from spricer.mc.coupon_notes import price_coupon_note
    from spricer.mc.greeks import coupon_note_greeks
    from web.coupons import basket_of, greeks_json, result_json

    data = default_data()
    rows = default_underlyings(data)
    terms = build_coupon(CATALOG["Phoenix autocall"], default_terms(CATALOG["Phoenix autocall"]))
    basket = basket_of(rows, None, data)
    result = result_json(price_coupon_note(terms.note, basket, n_paths=4_000))
    greeks = greeks_json(coupon_note_greeks(terms.note, basket, n_paths=4_000), basket, rows, 1e6)
    rows = brick_rows(terms.note, result, greeks)
    assert sum(r["Price (%)"] for r in rows[:-1]) == pytest.approx(rows[-1]["Price (%)"])
    for key in ("Delta (%)", "Gamma (%)", "Vega (%)", "Theta (%)", "Rho (%)"):
        assert sum(r[key] for r in rows[:-1]) == pytest.approx(rows[-1][key], abs=1e-9)


# --- The correlation typed pair by pair, and rows added on the page --------------------------


def test_correlation_pairs_keep_what_was_typed_and_fill_both_sides():
    from web.coupons import correlation_pairs, nearest_pairs, pairs_to_rows

    names = ["A", "B", "C"]
    pairs = correlation_pairs(names)
    assert [(p["First"], p["Second"]) for p in pairs] == [("A", "B"), ("A", "C"), ("B", "C")]
    assert all(p["Correlation"] == 0.6 for p in pairs)
    typed = [pairs[0] | {"Correlation": 0.2}, *pairs[1:]]
    assert correlation_pairs(names, typed)[0]["Correlation"] == 0.2
    rows = {r["Name"]: r for r in pairs_to_rows(names, typed)}
    assert rows["A"]["B"] == rows["B"]["A"] == 0.2
    assert rows["C"]["C"] == 1.0
    broken = [p | {"Correlation": c} for p, c in zip(pairs, (0.9, 0.9, -0.9), strict=True)]
    fixed = nearest_pairs(names, broken)
    matrix = correlation_matrix(names, pairs_to_rows(names, fixed))
    assert np.linalg.eigvalsh(matrix).min() > -1e-8  # a valid correlation matrix


def test_a_coupon_note_needs_its_terms_and_a_coupon_page():
    from web.coupons import coupon_spec_of, setup_coupon

    with pytest.raises(ValueError, match="Set the terms"):
        setup_coupon(None, [], None, default_data())
    with pytest.raises(ValueError, match="no coupon note"):
        coupon_spec_of({"slug": "call"})
