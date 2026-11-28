"""Note pages (capital protection, certificates, shark warrants): terms, tabs, risk."""

import numpy as np
import pytest

from spricer.monitoring import Monitoring
from web import registry
from web.market import default_data, market_from_data
from web.notes import CATALOG, build_note, default_terms, note_spec, shown_params, spot_profile

NOTE_PRODUCTS = [p for p in registry.PRODUCTS if note_spec(p) is not None]
MARKET = market_from_data(default_data())


def store(name: str, **terms):
    spec = CATALOG[name]
    return {"slug": registry.slugify(name), "terms": default_terms(spec) | terms}


def position(name: str, **terms):
    return build_note(CATALOG[name], store(name, **terms)["terms"], MARKET)


# --- Model -------------------------------------------------------------------------------------


def test_every_note_of_the_gallery_has_a_page():
    names = {p.name for p in NOTE_PRODUCTS}
    assert names == set(CATALOG)
    assert note_spec(registry.BY_SLUG["call"]) is None


def test_initial_level_spread_and_maturity():
    today = position("Participation note")
    assert today.note.initial == MARKET.spot
    assert today.performance_pct == pytest.approx(100.0)
    alive = position("Participation note", initial=80.0)
    assert alive.performance_pct == pytest.approx(125.0)
    spread = position("Participation note", spread_bp=100.0)
    assert spread.value() < today.value()
    assert spread.bond_pct() == pytest.approx(100.0 * np.exp(-(MARKET.rate + 0.01) * 3.0))
    shorter = today.at(1.0)
    assert shorter.maturity == 1.0
    assert today.value(maturity=1.0) == pytest.approx(float(shorter.value(MARKET)))


def test_toggles_and_monitoring():
    capped = position("Bonus certificate", capped=True)
    assert "Cap" in [lv.name for lv in capped.note.levels]
    assert [p.key for p in shown_params(CATALOG["Bonus certificate"], {"capped": False})] == [
        "bonus",
        "barrier",
        "participation",
        "strike",
    ]
    daily = position("Shark note (up)", monitoring="daily")
    assert daily.monitoring is Monitoring.DISCRETE
    assert daily.at(1.0).legs[1].brick.observations == 252
    assert daily.warning() is None
    short = position("Shark note (up)", monitoring="daily", maturity=0.02)
    assert "approximate" in short.warning()
    assert position("Participation note", monitoring="daily").monitoring is Monitoring.EUROPEAN


@pytest.mark.parametrize(
    ("terms", "message"),
    [
        ({"maturity": "x"}, "maturity must be a number"),
        ({"notional": 0.0}, "notional must be positive"),
        ({"initial": -5.0}, "initial level must be positive"),
        ({"spread_bp": "x"}, "funding spread must be a number"),
        ({"bonus": None}, "Bonus level must be a number"),
    ],
)
def test_invalid_terms_are_explained(terms, message):
    with pytest.raises(ValueError, match=message):
        position("Bonus certificate", **terms)


def test_spot_profile_matches_the_closed_form_greeks():
    pos = position("Participation note")
    profile = spot_profile(pos, np.array([100.0]))
    from web.notes import desk_greeks

    desk = desk_greeks(pos.greeks(), MARKET.spot)
    assert profile["Price (%)"][0] == pytest.approx(pos.value())
    assert profile["Delta (%)"][0] == pytest.approx(desk["Delta (%)"], rel=1e-3)
    assert profile["Gamma (%)"][0] == pytest.approx(desk["Gamma (%)"], rel=1e-2)
    assert profile["Vega (%)"][0] == pytest.approx(desk["Vega (%)"], rel=1e-2)
    # one calendar day on the surface: the closed-form theta holds each brick's volatility
    assert profile["Theta (%)"][0] == pytest.approx(desk["Theta (%)"], rel=0.1)
    assert profile["Rho (%)"][0] == pytest.approx(desk["Rho (%)"], rel=1e-2)


# --- Tabs ----------------------------------------------------------------------------------------


# --- Hedging tab on a note --------------------------------------------------------------------


def test_a_rebate_paid_along_the_path_has_greeks():
    note = position("Shark note (up)", monitoring="continuous")
    assert np.isfinite(float(note.greeks().delta))


def test_a_coupon_note_with_a_path_barrier_has_both_cases_before_its_price():
    from web.coupons import CATALOG as COUPONS
    from web.coupons import build_coupon
    from web.coupons import default_terms as coupon_terms
    from web.scenarios import coupon_scenarios

    spec = COUPONS["Barrier reverse convertible"]
    note = build_coupon(spec, coupon_terms(spec) | {"monitoring": "continuous"}).note
    _, rows = coupon_scenarios(note)
    assert [name for name, _ in rows] == [
        "Paid, barrier never breached",
        "Paid, barrier breached during the life",
    ]


def test_a_one_touch_observed_along_the_path_has_greeks():
    from spricer.bricks import OneTouch

    touch = OneTouch("up", 120.0, 1.0, Monitoring.CONTINUOUS)
    assert float(touch.greeks(MARKET).delta) > 0.0
    at_maturity = OneTouch("up", 120.0, 1.0)  # a digital call
    assert float(at_maturity.greeks(MARKET).delta) > 0.0


def test_a_european_coupon_note_before_its_price_has_one_row():
    from web.coupons import CATALOG as COUPONS
    from web.coupons import build_coupon
    from web.coupons import default_terms as coupon_terms
    from web.scenarios import coupon_scenarios

    spec = COUPONS["Reverse convertible"]
    _, rows = coupon_scenarios(build_coupon(spec, coupon_terms(spec)).note)
    assert [name for name, _ in rows] == ["Paid at maturity"]
