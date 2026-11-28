"""Dash application: registry, thumbnails, market store and callbacks, without a browser."""

import base64
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from spricer.market import InterpolatedVolSurface
from spricer.products.capital_protection import NOTE_CATALOG
from spricer.products.coupon_notes import COUPON_NOTE_CATALOG
from spricer.products.participation import (
    PARTICIPATION_CATALOG,
    SHARK_WARRANTS,
    YIELD_CERTIFICATES,
)
from spricer.strategies import CATALOG
from web import registry
from web.market import MATURITY, default_data, market_from_data, strike_field
from web.thumbnails import payoff_data_uri, payoff_svg

# --- Registry and thumbnails -----------------------------------------------------------------


def test_every_product_of_the_library_is_in_the_gallery_once():
    names = [p.name for p in registry.PRODUCTS]
    expected = [s.name for s in CATALOG] + [s.name for s in NOTE_CATALOG]
    expected += [s.name for s in COUPON_NOTE_CATALOG + PARTICIPATION_CATALOG]
    expected += [s.name for s in YIELD_CERTIFICATES + SHARK_WARRANTS]
    for name in expected:
        assert names.count(name) == 1, name
    assert len({p.slug for p in registry.PRODUCTS}) == len(registry.PRODUCTS)
    assert len(registry.PRODUCTS) == 56  # the count given in the README
    assert sum(p.family == registry.BARRIERS for p in registry.PRODUCTS) == 10
    assert sum(p.family == registry.CERTIFICATES for p in registry.PRODUCTS) == 8
    assert {p.family for p in registry.PRODUCTS} == set(registry.FAMILIES)
    assert registry.find("bull-call-spread") is not None
    assert registry.find("nothing") is None


def test_search_matches_every_word():
    assert [p.name for p in registry.matching("call spread")] == [
        "Bull call spread",
        "Bear call spread",
        "Digital call by call spread",
    ]
    assert {p.family for p in registry.matching("autocall")} == {registry.AUTOCALLS}
    assert registry.matching("") == list(registry.PRODUCTS)
    assert registry.matching("zzz") == []
    assert registry.slugify("Shark note (up)") == "shark-note-up"


@pytest.mark.parametrize("product", registry.PRODUCTS, ids=lambda p: p.slug)
def test_thumbnails_are_valid_svg_inside_their_box(product):
    svg = payoff_svg(product)
    root = ET.fromstring(svg)
    lines = root.findall("{http://www.w3.org/2000/svg}polyline")
    assert len(lines) == 2
    for line in lines:
        xy = np.array([[float(v) for v in p.split(",")] for p in line.attrib["points"].split()])
        assert np.all((xy[:, 0] >= 0) & (xy[:, 0] <= 240))
        assert np.all((xy[:, 1] >= 0) & (xy[:, 1] <= 140))
    markers = root.findall("{http://www.w3.org/2000/svg}line")
    assert len(markers) == (product.marker is not None)
    decoded = base64.b64decode(payoff_data_uri(product).split(",", 1)[1]).decode()
    assert decoded == svg


def test_a_flat_payoff_is_drawn_in_the_middle():
    flat = registry.Product("x", "Flat", registry.OPTIONS, "", lambda s: np.full_like(s, 3.0))
    root = ET.fromstring(payoff_svg(flat))
    line = root.findall("{http://www.w3.org/2000/svg}polyline")[1]
    ys = {float(p.split(",")[1]) for p in line.attrib["points"].split()}
    assert ys == {70.0}


# --- Market store ------------------------------------------------------------------------------


def test_default_market_round_trips():
    data = default_data()
    market = market_from_data(data)
    assert market.spot == 100.0
    assert isinstance(market.vol, InterpolatedVolSurface)
    assert data["rows"][0][MATURITY] == 0.25
    assert strike_field(100.0) in data["rows"][0]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"spot": None}, "spot must be a number"),
        ({"spot": -1.0}, "spot must be positive"),
        ({"rate_pct": "abc"}, "rate must be a number"),
        ({"dividend_pct": float("nan")}, "dividend yield must be a number"),
        ({"rows": []}, "at least one maturity"),
    ],
)
def test_invalid_market_data_is_explained(change, message):
    with pytest.raises(ValueError, match=message):
        market_from_data(default_data() | change)


def test_a_missing_volatility_is_named():
    data = default_data()
    data["rows"][1][strike_field(100.0)] = None
    with pytest.raises(ValueError, match="volatility at 100%"):
        market_from_data(data)


def test_empty_rows_are_ignored_and_rows_are_sorted():
    data = default_data()
    data["rows"] = [*reversed(data["rows"]), {MATURITY: None}]
    market = market_from_data(data)
    assert isinstance(market.vol, InterpolatedVolSurface)
    assert list(market.vol.maturities) == sorted(market.vol.maturities)


def test_the_market_panel_draws_the_skew_and_the_surface():
    from spricer.market import FlatVol, Market
    from web import figures

    market = market_from_data(default_data())
    assert len(figures.smile_figure(market).data) == 3  # three maturities
    assert len(figures.surface_figure(market).data) == 1
    flat = Market(100.0, 0.03, 0.0, FlatVol(0.2))
    assert len(figures.smile_figure(flat).data) == 0  # no smile to draw
    assert len(figures.surface_figure(flat).data) == 0


def test_an_unreadable_funding_spread_is_no_spread():
    from web.market import funding_bp

    assert funding_bp({"funding_bp": "x"}) == 0.0
    assert funding_bp({"funding_bp": float("nan")}) == 0.0
    assert funding_bp({"funding_bp": 25.0}) == 25.0


def test_the_finder_answers_become_terms_of_the_product_pages():
    from spricer.finder import Objective, Profile, View
    from web.view.finder import prefill

    protected = prefill(Profile(View.MILD_BULL, 0.0, Objective.GROWTH, horizon=2.0))
    assert protected == {"maturity": "2", "protection": "100"}
    buffered = prefill(Profile(View.MILD_BULL, 20.0, Objective.GROWTH, horizon=2.0))
    assert buffered == {"maturity": "2", "protection": "80", "buffer": "20"}
    at_risk = prefill(Profile(View.BULLISH, 100.0, Objective.GROWTH))
    assert at_risk == {"maturity": "3"}
