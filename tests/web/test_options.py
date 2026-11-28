"""Option product pages: terms, position, tabs and readings, without a browser."""

import numpy as np
import pytest

from spricer.bricks import BarrierOption
from spricer.hedging import static_hedge
from spricer.monitoring import Monitoring
from web import explain as ex
from web import figures, registry
from web.market import default_data, market_from_data
from web.options import (
    OptionSetup,
    breakevens,
    build_position,
    decomposition,
    display_greeks,
    leg_name,
    setup_of,
)

OPTION_PRODUCTS = [p for p in registry.PRODUCTS if setup_of(p) is not None]
MARKET = market_from_data(default_data())


def setup(slug: str) -> OptionSetup:
    found = setup_of(registry.BY_SLUG[slug])
    assert found is not None
    return found


def maybe(slug: str) -> OptionSetup | None:
    return setup_of(registry.BY_SLUG[slug])


def store(slug: str, **terms):
    return {"slug": slug, "terms": setup(slug).default_terms() | terms}


def position(slug: str, **terms):
    return build_position(setup(slug), store(slug, **terms)["terms"], MARKET)


# --- Setups and positions ---------------------------------------------------------------------


def test_every_option_and_barrier_option_has_a_page():
    assert len(OPTION_PRODUCTS) == sum(
        p.family in (registry.OPTIONS, registry.BARRIERS) and p.group != "Sharks"
        for p in registry.PRODUCTS
    )
    assert maybe("phoenix-autocall") is None
    assert maybe("shark-warrant-call") is None
    barrier = setup("down-and-in-put")
    assert barrier.barrier_type == "down-and-in"
    assert barrier.kind == "put"
    assert "comes alive" in barrier.description
    assert setup("up-and-out-call").default_terms()["barrier"] == 130.0


def test_a_short_position_flips_price_and_greeks():
    long, short = position("call"), position("call", side="Short")
    assert short.price_pct() == pytest.approx(-long.price_pct())
    assert display_greeks(short.strategy, MARKET)["Delta (%)"] == pytest.approx(
        -display_greeks(long.strategy, MARKET)["Delta (%)"]
    )


@pytest.mark.parametrize(
    ("terms", "message"),
    [
        ({"maturity": None}, "maturity must be a number"),
        ({"maturity": -1.0}, "maturity must be positive"),
        ({"notional": float("inf")}, "notional must be positive"),
        ({"strike_0": "x"}, "strike must be a number"),
    ],
)
def test_invalid_terms_are_explained(terms, message):
    with pytest.raises(ValueError, match=message):
        position("call", **terms)


def test_barrier_options_by_monitoring():
    continuous = position("down-and-out-call", barrier=80.0, monitoring="continuous")
    daily = position("down-and-out-call", barrier=80.0, monitoring="daily")
    european = position("down-and-out-call", barrier=80.0, monitoring="european")
    # observed more often, a knock-out is touched more often and worth less
    assert continuous.price_pct() < daily.price_pct() < european.price_pct()
    brick = daily.strategy.legs[0].brick
    assert isinstance(brick, BarrierOption)
    assert brick.observations == 252
    assert not continuous.barrier_crossed
    assert position("down-and-out-call", barrier=110.0).barrier_crossed
    assert position("up-and-in-put", barrier=95.0).barrier_crossed
    assert not position("call").barrier_crossed


def test_leg_names():
    rows = decomposition(position("call-butterfly"))
    assert [r["Brick"] for r in rows] == ["Long call", "Short 2 calls", "Long call", "Total"]
    assert leg_name(position("covered-call").strategy.legs[0]) == "Long underlying"
    assert leg_name(position("box-spread").strategy.legs[0]).startswith("Long")
    digital = decomposition(position("digital-call"))
    assert "pays 10%" in digital[0]["Terms"]
    barrier = decomposition(position("up-and-out-call"))
    assert barrier[0]["Brick"].startswith("Long ")
    assert "H 130%" in barrier[0]["Terms"]
    assert len(barrier) == 1


def test_leg_names_of_cash_and_bond_legs():
    from spricer.bricks import Underlying, ZeroCoupon
    from spricer.strategies import Leg

    assert leg_name(Leg(ZeroCoupon(1.0), -3.0)) == "Short zero-coupon"
    assert leg_name(Leg(Underlying(1.0), 2.0)) == "Long 2 underlying"


def test_breakevens():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    assert breakevens(x, np.array([-1.0, 1.0, 1.0, -1.0])) == [0.5, 2.5]
    assert breakevens(x, np.array([0.0, 1.0, 0.0, 0.0])) == [0.0, 2.0]
    assert breakevens(x, np.array([1e-15, -1e-15, 0.0, 1e-16])) == []


# --- Callbacks ---------------------------------------------------------------------------------


HEDGE_ARGS = ("call", 100.0, 0.25)


# --- Readings ----------------------------------------------------------------------------------


def test_static_reading_of_a_flat_gamma_position():
    pos = position("synthetic-forward")
    hedge = static_hedge(pos.strategy.greeks(MARKET))
    lines = ex.static_reading(hedge, 10, short=False)
    assert not any("short gamma" in line or "long gamma" in line for line in lines)
    assert "no gamma" in lines[-1]


def test_only_a_flat_payoff_is_drawn_against_the_underlying():
    names = [t.name for t in figures.option_payoff_figure(position("box-spread")).data]
    assert "Underlying" in names  # the delta-one line next to a payoff that does not move
    names = [t.name for t in figures.option_payoff_figure(position("call")).data]
    assert "Underlying" not in names


def test_european_barrier_payoff_has_no_two_scenarios():
    pos = position("up-and-out-call", monitoring="european")
    assert pos.strategy.legs[0].brick.monitoring is Monitoring.EUROPEAN
    fig = figures.option_payoff_figure(pos)
    assert fig.data[-1].name == "Paid at maturity"


def test_a_brick_without_strike_or_volatility_has_fewer_terms():
    rows = decomposition(position("covered-call"))
    underlying = next(r for r in rows if "K " not in r["Terms"] and r["Brick"] != "Total")
    assert "σ" not in underlying["Terms"]  # the underlying has no volatility of its own


def test_a_barrier_observed_along_the_path_is_drawn_and_tabled_both_ways():
    from web.scenarios import option_breakevens, option_scenarios

    pos = position("up-and-out-call", monitoring="continuous")
    names = [t.name for t in figures.option_payoff_figure(pos).data]
    assert "Barrier never touched" in names
    assert "Barrier touched" in names
    _, rows = option_scenarios(pos)
    assert len(rows) == 4  # paid and gained, the barrier touched or not
    assert option_breakevens(pos)
