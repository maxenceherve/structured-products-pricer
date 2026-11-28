"""What the session keeps, and the computations Streamlit keeps in its cache.

Streamlit runs the whole page again at every click. The market of the session lives in
``st.session_state``; the slow computations (the Monte Carlo of the coupon notes) are cached, so
a click on a tab or a hedging option does not price the note again.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from spricer.market import Market
from spricer.mc.coupon_notes import price_coupon_note
from spricer.mc.greeks import coupon_note_greeks, coupon_note_profile
from web.coupons import greeks_json, result_json, setup_coupon
from web.market import MarketData, default_data, market_from_data

MARKET = "market"
PROFILE_LEVELS = np.linspace(40.0, 160.0, 25)
PROFILE_PATHS = 20_000


def market_data() -> MarketData:
    """The market of the session: the synthetic default until the user changes it."""
    if MARKET not in st.session_state:
        st.session_state[MARKET] = default_data()
    data: MarketData = st.session_state[MARKET]
    return data


def set_market_data(data: MarketData) -> None:
    """Replace the market of the session."""
    st.session_state[MARKET] = data


def market_of(data: MarketData) -> Market:
    """The market built from the session data (a few milliseconds: no need to keep it)."""
    return market_from_data(data)


# --- Coupon notes: Monte Carlo price, Greeks and their curves ---------------------------------


@st.cache_data(max_entries=32, show_spinner=False)
def coupon_price(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Monte Carlo price of a coupon note and of its legs."""
    terms, basket = _setup(snapshot)
    return result_json(
        price_coupon_note(terms.note, basket, terms.spread, n_paths=snapshot["paths"])
    )


@st.cache_data(max_entries=32, show_spinner=False)
def coupon_greeks(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Monte Carlo Greeks of a coupon note, by bump and revalue on the same paths."""
    terms, basket = _setup(snapshot)
    greeks = coupon_note_greeks(terms.note, basket, terms.spread, n_paths=snapshot["paths"])
    return greeks_json(greeks, basket, snapshot["rows"], terms.notional)


@st.cache_data(max_entries=32, show_spinner=False)
def coupon_profile(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Price and Greeks of a coupon note if the underlyings stood elsewhere today."""
    terms, basket = _setup(snapshot)
    today = basket.today_worst_pct()
    levels = np.union1d(PROFILE_LEVELS, [round(today, 6)])
    profile = coupon_note_profile(
        terms.note, basket, 100.0 * levels / today, terms.spread, n_paths=PROFILE_PATHS
    )
    return {
        "levels": levels.tolist(),
        "today": today,
        "profile": {k: v.tolist() for k, v in profile.items()},
    }


def _setup(snapshot: dict[str, Any]) -> Any:
    store = {"slug": snapshot["slug"], "terms": snapshot["terms"]}
    return setup_coupon(store, snapshot["rows"], snapshot["corr"], snapshot["market"])
