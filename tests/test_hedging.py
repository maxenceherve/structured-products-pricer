"""Static hedge: delta, then gamma and delta."""

import numpy as np
import pytest

from spricer import strategies as strat
from spricer.bricks import EuropeanOption
from spricer.conventions import Greeks
from spricer.hedging import static_hedge
from spricer.market import FlatVol, Market

FLAT = Market(100.0, 0.03, 0.01, FlatVol(0.20))


def test_static_hedges_neutralise_their_targets():
    position = strat.straddle(100.0, 1.0).short().greeks(FLAT)
    short_dated = EuropeanOption("call", 100.0, 0.25).greeks(FLAT)

    delta = static_hedge(position)
    assert float(delta.hedged.delta) == pytest.approx(0.0, abs=1e-12)
    assert len(delta.legs) == 1

    gamma = static_hedge(position, ("calls", short_dated))
    assert float(gamma.hedged.delta) == pytest.approx(0.0, abs=1e-12)
    assert float(gamma.hedged.gamma) == pytest.approx(0.0, abs=1e-12)
    assert gamma.legs[0].quantity > 0.0  # short gamma: buy options
    assert gamma.legs[-1].name == "Underlying"  # the shares come last


def test_static_hedge_refuses_an_option_without_gamma():
    position = strat.call(100.0, 1.0).greeks(FLAT)
    no_gamma = Greeks(*(np.asarray(x) for x in (1.0, 0.0, 0.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="no gamma"):
        static_hedge(position, ("forward", no_gamma))
