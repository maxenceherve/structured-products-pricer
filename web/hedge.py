"""Hedging tab, the same on every product page: a static hedge of the Greeks.

Shares of the underlying for the delta, and a listed option for the gamma, for the notional of
the terms. It works on :class:`Subject`: the option position on an option page; on a note page
the issuer who sold the note hedges it, underlying by underlying for a worst-of.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spricer.bricks import EuropeanOption
from spricer.conventions import Greeks, to_desk
from spricer.hedging import StaticHedge, static_hedge
from spricer.market import Market
from spricer.products.notes import NOTIONAL
from web import registry
from web.coupons import underlying_market
from web.explain import spaced
from web.market import MarketData, funding_bp, market_from_data
from web.notes import NotePosition, build_note, note_spec
from web.options import Position, build_position, setup_of

HEDGES = ("Delta", "Delta + gamma")


def resolve(store: dict[str, Any] | None, data: MarketData) -> Position | NotePosition:
    """The option or note of a page's terms; ValueError when they cannot be priced."""
    if not store:
        raise ValueError("Set the terms of the product.")
    product = registry.find(store.get("slug", ""))
    if product is None:
        raise ValueError("This page has no product to price.")
    try:
        market = market_from_data(data)
    except ValueError as exc:
        raise ValueError(f"The market data are invalid: {exc}") from None
    setup = setup_of(product)
    if setup is not None:
        return build_position(setup, store["terms"], market)
    spec = note_spec(product)
    if spec is not None:
        return build_note(spec, store["terms"], market, funding_bp(data))
    raise ValueError("This page has no product to price.")


@dataclass(frozen=True)
class Subject:
    """What the tab hedges.

    Attributes
    ----------
    hedged
        Name of the position hedged ("Position: long call", "Issuer, short the note").
    short
        The hedged position is short (a market maker or an issuer).
    greeks
        Raw Greeks of one unit of the hedged position.
    units
        Units in the notional of the terms (options, or lots of 100 of notional).
    desk_notional
        Notional of one unit, to show the Greeks in % (the spot for an option, 100 for a note).
    market
        Today's market of the underlying.
    """

    hedged: str
    short: bool
    greeks: Greeks
    units: float
    desk_notional: float
    market: Market


def subject_of(item: Position | NotePosition) -> Subject:
    """The subject of an option position or of a note."""
    if isinstance(item, NotePosition):
        return Subject(
            f"Issuer, short the {item.note.name.lower()}",
            True,
            item.greeks() * -1.0,
            item.notional / NOTIONAL,
            NOTIONAL,
            item.market,
        )
    spot = item.market.spot
    return Subject(
        f"Position: {item.name}",
        item.short,
        item.strategy.greeks(item.market),
        item.notional / spot,
        spot,
        item.market,
    )


def coupon_subjects(greeks: dict[str, Any], data: MarketData) -> list[Subject]:
    """The issuer's position in each underlying of a coupon note, from its Monte Carlo Greeks."""
    out = []
    for asset, row in zip(greeks["assets"], greeks["rows"], strict=True):
        market = underlying_market(row, data)
        spot = market.spot
        raw = Greeks(
            -asset["delta"] / spot,
            -100.0 * asset["gamma"] / spot**2,
            -100.0 * asset["vega"],
            np.zeros(()),
            np.zeros(()),
        )
        out.append(
            Subject(
                f"Issuer, short the note on {asset['name']}",
                True,
                raw,
                greeks["notional"] / NOTIONAL,
                NOTIONAL,
                market,
            )
        )
    return out


@dataclass(frozen=True)
class HedgeRow:
    """One line of the hedge table: what is held or traded, and its Greeks in % of notional."""

    name: str
    delta: float
    gamma: float
    vega: float


def hedge_of(subject: Subject, option: tuple[str, float, float] | None) -> StaticHedge:
    """The hedge of a subject: shares only, or a listed option (kind, strike %, years) first."""
    listed = None
    if option is not None:
        kind, strike, maturity = option
        if not strike or not maturity or strike <= 0 or maturity <= 0:
            raise ValueError("The hedging option needs a positive strike and maturity.")
        contract = EuropeanOption(
            "put" if kind == "put" else "call", strike / 100.0 * subject.market.spot, maturity
        )
        listed = (f"{contract.kind}s K {strike:g}% {maturity:g}y", contract.greeks(subject.market))
    return static_hedge(subject.greeks, listed)


def hedge_rows(subject: Subject, hedge: StaticHedge) -> list[HedgeRow]:
    """The position, each trade for the notional of the terms, then the total."""
    spot, notional = subject.market.spot, subject.desk_notional

    def row(name: str, g: Greeks) -> HedgeRow:
        d = to_desk(g, spot=spot, notional=notional)
        return HedgeRow(name, 100.0 * float(d.delta), 100.0 * float(d.gamma), float(d.vega))

    rows = [row(subject.hedged, hedge.position)]
    for leg in hedge.legs:
        quantity = leg.quantity * subject.units
        if round(abs(quantity)) == 0:
            continue  # nothing to trade
        verb = "Buy" if quantity > 0 else "Sell"
        what = leg.name if leg.name != "Underlying" else "shares"
        rows.append(row(f"{verb} {spaced(abs(quantity))} {what}", leg.greeks * leg.quantity))
    rows.append(row("Total", hedge.hedged))
    return rows
