"""The solver under the terms: the value of one term that gives a target price.

The other terms stay fixed. The three families share it; only their price function differs: a
closed form for options and notes, the Monte Carlo on one set of paths for coupon notes (so the
noise does not move from one try to the next).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from spricer.mc.coupon_notes import evaluate_note, simulate_note
from spricer.solve import solve_on_grid
from web.coupons import SOLVE_BOUNDS, CouponTerms
from web.notes import NotePosition, shown_params
from web.options import Position, build_position

LEVELS = np.linspace(0.5, 400.0, 400)  # a level or an amount, in %
MATURITIES = np.geomspace(0.02, 30.0, 60)
SPREADS = np.linspace(0.0, 2000.0, 81)  # bp
COUPON_POINTS = 41
Priced = tuple[Callable[[float], float], Any, float, str, str]


@dataclass(frozen=True)
class Answer:
    """The term found: its name, its value with its unit, and the price it gives."""

    key: str
    label: str
    value: float
    unit: str
    price: float

    def message(self) -> str:
        """What the solver found, in Markdown."""
        return (
            f"**{self.label} = {self.value:g}{self.unit}** gives a price of "
            f"**{self.price:.2f} %**. Click Price to see the product with it."
        )


def solvable_terms(item: Position | NotePosition | CouponTerms) -> dict[str, str]:
    """The terms the solver can look for, by key, with their labels."""
    if isinstance(item, Position):
        out = {f"strike_{i}": label for i, label in enumerate(item.setup.strike_labels)}
        if item.setup.uses_payout:
            out["payout"] = "Amount paid"
        if item.setup.barrier_type is not None:
            out["barrier"] = "Barrier"
        return out | {"maturity": "Maturity"}
    if isinstance(item, NotePosition):
        out = {p.key: p.label for p in item.spec.params if p.kind != "toggle"}
        return out | {"maturity": "Maturity", "spread_bp": "Funding spread"}
    out = {p.key: p.label for p in item.spec.params if p.kind == "pct"}
    return out | {"spread_bp": "Funding spread"}


def _option_terms(position: Position, terms: dict[str, Any], key: str) -> Priced:
    labels = solvable_terms(position)

    def price(x: float) -> float:
        return build_position(position.setup, {**terms, key: x}, position.market).price_pct()

    unit = " years" if key == "maturity" else " %"
    grid = MATURITIES if key == "maturity" else LEVELS
    return price, grid, float(terms[key]), labels[key], unit


def _note_terms(position: NotePosition, terms: dict[str, Any], key: str) -> Priced:
    market, spread = position.market, position.spread
    if key == "maturity":
        return (
            lambda x: float(position.at(x).value(market, spread)),
            MATURITIES,
            position.maturity,
            "Maturity",
            " years",
        )
    if key == "spread_bp":
        return (
            lambda x: float(position.note.value(market, x / 1e4)),
            SPREADS,
            1e4 * spread,
            "Funding spread",
            " bp",
        )
    param = next(p for p in position.spec.params if p.key == key)
    if param not in shown_params(position.spec, terms):
        raise ValueError(f"Switch the {param.label.lower()} on to solve for it.")
    return (
        lambda x: float(position.build({**position.values, key: x}).value(market, spread)),
        LEVELS,
        position.values[key],
        param.label,
        " %",
    )


def solve(item: Position | NotePosition, terms: dict[str, Any], key: str, target: float) -> Answer:
    """The value of term ``key`` that prices an option or a note at ``target`` %."""
    if key not in solvable_terms(item):
        raise ValueError("This term cannot be solved.")
    if isinstance(item, NotePosition):
        price, grid, current, label, unit = _note_terms(item, terms, key)
    else:
        price, grid, current, label, unit = _option_terms(item, terms, key)
    solution = solve_on_grid(price, float(target), grid, current, label.lower())
    value = round(solution.value, 3 if key == "maturity" else 2)
    return Answer(key, label, value, unit, solution.price)


def solve_coupon(terms: CouponTerms, basket: Any, key: str, target: float, paths: int) -> Answer:
    """The value of term ``key`` that prices a coupon note at ``target`` %, on one path set."""
    if key not in solvable_terms(terms):
        raise ValueError("This term cannot be solved.")
    simulated = simulate_note(terms.note, basket, n_paths=paths)

    def result(x: float) -> Any:
        if key == "spread_bp":
            return evaluate_note(terms.note, basket, simulated, x / 1e4)
        return evaluate_note(terms.build({**terms.values, key: x}), basket, simulated, terms.spread)

    if key == "spread_bp":
        label, unit, grid, current = "Funding spread", " bp", SPREADS, 1e4 * terms.spread
    else:
        label, unit = terms.spec.param(key).label, " %"
        low, high = SOLVE_BOUNDS.get(key, (1.0, 200.0))
        grid, current = np.linspace(low, high, COUPON_POINTS), terms.values[key]
    error = result(current).total.std_error
    solution = solve_on_grid(
        lambda x: result(x).total.value,
        float(target),
        grid,
        current,
        label.lower(),
        tolerance=max(0.01, 2.0 * error),
    )
    return Answer(key, label, round(solution.value, 2), unit, solution.price)
