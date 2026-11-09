"""Static hedge of an option position: neutralise the delta, or the gamma and then the delta.

The underlying has a delta of one and no gamma, so it can only neutralise the delta. A vanilla
option has gamma: ``-Gamma_position / Gamma_option`` options make the position gamma-neutral,
and the shares then neutralise the delta left by the position and the options together. The
underlying always comes last for that reason (Hull, ch. 19).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spricer.conventions import Greeks


@dataclass(frozen=True)
class HedgeLeg:
    """An instrument of the hedge and the quantity traded (positive: bought)."""

    name: str
    quantity: float
    greeks: Greeks  # per unit


@dataclass(frozen=True)
class StaticHedge:
    """A position, its hedge, and the Greeks before and after (raw, in currency)."""

    position: Greeks
    legs: tuple[HedgeLeg, ...]

    @property
    def hedged(self) -> Greeks:
        """Greeks of the position plus its hedge."""
        total = self.position
        for leg in self.legs:
            total = total + leg.greeks * leg.quantity
        return total


def _underlying_greeks() -> Greeks:
    one, zero = np.ones(()), np.zeros(())
    return Greeks(one, zero, zero, zero, zero)


def static_hedge(position: Greeks, option: tuple[str, Greeks] | None = None) -> StaticHedge:
    """Neutralise the delta, and the gamma first when a hedging option is given.

    Parameters
    ----------
    position
        Raw Greeks of the position to hedge.
    option
        Name and raw Greeks per unit of the option that hedges the gamma; none for a delta
        hedge.

    Raises
    ------
    ValueError
        When the option has no gamma.
    """
    legs: list[HedgeLeg] = []
    exposure = position
    if option is not None:
        name, g = option
        if abs(float(g.gamma)) < 1e-14:
            raise ValueError(f"{name} has no gamma: it cannot hedge the gamma")
        q = -float(position.gamma) / float(g.gamma)
        legs.append(HedgeLeg(name, q, g))
        exposure = exposure + g * q
    legs.append(HedgeLeg("Underlying", -float(exposure.delta), _underlying_greeks()))
    return StaticHedge(position, tuple(legs))
