"""The terms form of a product page, one per family: options, notes and coupon notes.

Each input keeps its value for the whole session (``persist_state``), so a product found again
shows the terms it had. Each form returns what the Price button prices.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from spricer.products.capital_protection import NoteSpec
from spricer.products.coupon_notes import FREQUENCIES, CouponNoteSpec
from web import coupons, notes
from web.explain import spaced
from web.options import MONITORING_HELP, MONITORING_LABELS, OptionSetup
from web.registry import Product
from web.view.grid import Column, grid
from web.view.state import market_data

PATHS = (20_000, 50_000, 100_000)


# --- Inputs -------------------------------------------------------------------------------------


def key_of(product: Product, term: str) -> str:
    """Session key of a term's input on a product page."""
    return f"{product.slug}:{term}"


def number(
    product: Product,
    term: str,
    label: str,
    default: float | None,
    step: float,
    placeholder: str | None = None,
    disabled: bool = False,
) -> float | None:
    """A number input; None when left empty (``placeholder`` says what it means then)."""
    key = key_of(product, term)
    st.session_state.setdefault(key, default)
    return st.number_input(
        label,
        step=step,
        format="%g",
        key=key,
        placeholder=placeholder,
        disabled=disabled,
        persist_state="session",
    )


def _space_thousands(key: str) -> None:
    value = to_number(st.session_state[key])
    if isinstance(value, float):
        st.session_state[key] = spaced(value)


def to_number(value: str) -> float | str:
    """A typed amount ("1 000 000") as a number; what cannot be read is left as typed."""
    try:
        return float(value.replace(" ", "").replace("\u00a0", "").replace(",", ""))
    except ValueError:
        return value


def notional(product: Product, default: float) -> Any:
    """The notional, typed and shown with a space between thousands: 1 000 000."""
    key = key_of(product, "notional")
    st.session_state.setdefault(key, spaced(default))
    text = st.text_input(
        "Notional", key=key, on_change=_space_thousands, args=(key,), persist_state="session"
    )
    return to_number(text)


def choice(product: Product, term: str, label: str, options: dict[Any, str], default: Any) -> Any:
    """A drop-down list; ``options`` maps values to their labels."""
    key = key_of(product, term)
    st.session_state.setdefault(key, default)
    return st.selectbox(
        label, list(options), format_func=lambda v: options[v], key=key, persist_state="session"
    )


def switch(product: Product, term: str, label: str, default: bool) -> bool:
    """An on/off term."""
    key = key_of(product, term)
    st.session_state.setdefault(key, default)
    return bool(st.toggle(label, key=key, persist_state="session"))


def monitoring(product: Product, label: str, default: str) -> Any:
    """How a barrier is observed, with what each convention means."""
    value = choice(product, "monitoring", label, MONITORING_LABELS, default)
    st.caption(MONITORING_HELP)
    return value


def _pairs(items: list[Any]) -> list[list[Any]]:
    return [items[i : i + 2] for i in range(0, len(items), 2)]


# --- The three families -------------------------------------------------------------------------


def option_form(product: Product, setup: OptionSetup) -> dict[str, Any]:
    """Side, maturity, notional, strikes, and the payout or the barrier when there is one."""
    defaults = setup.default_terms()
    key = key_of(product, "side")
    st.session_state.setdefault(key, defaults["side"])
    terms: dict[str, Any] = {
        "side": st.segmented_control(
            "Position", ["Long", "Short"], key=key, required=True, persist_state="session"
        )
    }
    left, right = st.columns(2)
    with left:
        terms["maturity"] = number(
            product, "maturity", "Maturity (years)", defaults["maturity"], 0.25
        )
    with right:
        terms["notional"] = notional(product, defaults["notional"])
    st.divider()
    strikes = [(f"strike_{i}", label) for i, label in enumerate(setup.strike_labels)]
    for pair in _pairs(strikes):
        for column, (term, label) in zip(st.columns(2), pair, strict=False):
            with column:
                terms[term] = number(product, term, f"{label} (%)", defaults[term], 1.0)
    if setup.uses_payout:
        terms["payout"] = number(
            product, "payout", "Amount paid (% of notional)", defaults["payout"], 1.0
        )
    if setup.barrier_type is not None:
        terms["barrier"] = number(product, "barrier", "Barrier (%)", defaults["barrier"], 1.0)
        terms["monitoring"] = monitoring(product, "Barrier observed", defaults["monitoring"])
    st.caption("Strikes and barriers in % of today's spot, amounts in % of the notional.")
    return {"slug": product.slug, "terms": terms}


def note_form(product: Product, spec: NoteSpec) -> dict[str, Any]:
    """Maturity, notional, initial level, funding, then the levels of the note."""
    defaults = notes.default_terms(spec)
    terms: dict[str, Any] = {}
    left, right = st.columns(2)
    with left:
        terms["maturity"] = number(
            product, "maturity", "Maturity (years)", defaults["maturity"], 0.5
        )
        terms["initial"] = number(
            product, "initial", "Initial level", None, 1.0, placeholder="= spot today"
        )
    with right:
        terms["notional"] = notional(product, defaults["notional"])
        terms["spread_bp"] = number(
            product, "spread_bp", "Funding spread (bp)", None, 5.0, placeholder="= market"
        )
    st.divider()
    toggles = {p.key: p for p in spec.params if p.kind == "toggle"}
    levels = [p for p in spec.params if p.kind != "toggle"]
    for pair in _pairs(levels):
        for column, p in zip(st.columns(2), pair, strict=False):
            with column:
                toggle = toggles.get(notes.TOGGLED.get(p.key, ""))
                on = True
                if toggle is not None:
                    on = switch(product, toggle.key, toggle.label, bool(toggle.default))
                    terms[toggle.key] = on
                terms[p.key] = number(
                    product, p.key, f"{p.label} (%)", defaults[p.key], 1.0, disabled=not on
                )
    if spec.monitoring_choice:
        terms["monitoring"] = monitoring(product, "Barrier observed", defaults["monitoring"])
    st.caption(
        "Levels in % of the initial level, amounts in % of the notional. The issuer's funding "
        "spread discounts every cash flow of the note, not the underlying's drift."
    )
    return {"slug": product.slug, "terms": terms}


def coupon_form(product: Product, spec: CouponNoteSpec) -> dict[str, Any]:
    """The terms of a coupon note, its underlyings and their correlation, the paths."""
    defaults = coupons.default_terms(spec)
    terms: dict[str, Any] = {}
    left, right = st.columns(2)
    with left:
        terms["maturity"] = number(
            product, "maturity", "Maturity (years)", defaults["maturity"], 0.25
        )
        terms["frequency"] = choice(
            product, "frequency", "Observations", {f: f for f in FREQUENCIES}, "Quarterly"
        )
    with right:
        terms["notional"] = notional(product, defaults["notional"])
        terms["issue_price"] = number(product, "issue_price", "Issue price (%)", 100.0, 0.5)
    terms["spread_bp"] = number(
        product, "spread_bp", "Funding spread (bp)", None, 5.0, placeholder="= market"
    )
    st.divider()
    for pair in _pairs(list(spec.params)):
        for column, p in zip(st.columns(2), pair, strict=False):
            with column:
                if p.kind == "toggle":
                    terms[p.key] = switch(product, p.key, p.label, bool(p.default))
                else:
                    label = p.label if "%" in p.label or p.kind == "count" else f"{p.label} (%)"
                    step = 1.0 if p.kind == "count" else 0.5
                    terms[p.key] = number(product, p.key, label, defaults[p.key], step)
    if spec.monitoring_choice:
        terms["monitoring"] = monitoring(product, "Protection barrier observed", "european")
    st.divider()
    rows = underlyings(product)
    names = [str(r["Name"]) for r in rows]
    corr = correlation(product, names) if len(names) > 1 else []
    key = key_of(product, "paths")
    st.session_state.setdefault(key, PATHS[1])
    paths = st.selectbox(
        "Monte Carlo paths", PATHS, format_func=spaced, key=key, persist_state="session"
    )
    st.caption(
        "Levels in % of each underlying's initial level, coupons in % of the notional. Priced "
        "by Monte Carlo under the local volatility of each smile."
    )
    return {"slug": product.slug, "terms": terms, "rows": rows, "corr": corr, "paths": paths}


UNDERLYINGS = [
    Column("Name", "Name", 94, kind="text"),
    Column("Spot", "Spot", 56, step=1.0),
    Column("Initial level", "Initial", 56, step=1.0),
    Column("Dividend (%)", "Div. %", 50, step=0.25),
    Column("ATM vol 1y (%)", "Vol %", 50, step=0.5),
]
CORRELATIONS = [
    Column("First", "Pair", 100, kind="fixed"),
    Column("Second", "", 100, kind="fixed"),
    Column("Correlation", "Correlation", 96, step=0.05, low=-1.0, high=1.0),
]


def _version(product: Product, name: str) -> int:
    """Bumped when the rows change other than by typing: the cells then start again from them."""
    version: int = st.session_state.get(f"{key_of(product, name)}:version", 0)
    return version


def _replace(product: Product, name: str, rows: list[dict[str, Any]]) -> None:
    st.session_state[key_of(product, name)] = rows
    st.session_state[f"{key_of(product, name)}:version"] = _version(product, name) + 1
    st.rerun()


def underlyings(product: Product) -> list[dict[str, Any]]:
    """The underlyings: a table to type in, one added or the last removed (one to five)."""
    data = market_data()
    shown = st.session_state.get(key_of(product, "rows")) or coupons.default_underlyings(data)
    st.html('<div class="field-label">Underlyings (the note looks at the worst performance)</div>')
    key = f"{key_of(product, 'rows')}:{_version(product, 'rows')}"
    rows = grid(key, UNDERLYINGS, shown)
    st.session_state[key_of(product, "rows")] = rows
    with st.container(horizontal=True, gap="xsmall"):
        if st.button(
            "Add an underlying",
            icon=":material/add:",
            key=key_of(product, "add"),
            disabled=len(rows) >= coupons.MAX_UNDERLYINGS,
        ):
            _replace(product, "rows", coupons.add_underlying(rows, data))
        if st.button(
            "Remove the last",
            icon=":material/remove:",
            key=key_of(product, "remove"),
            disabled=len(rows) <= 1,
        ):
            _replace(product, "rows", rows[:-1])
    st.caption(
        "Type in the cells to change an underlying; add one for a worst-of. Each underlying uses "
        "the smile of the market panel, shifted to its own 1-year ATM volatility."
    )
    return rows


def correlation(product: Product, names: list[str]) -> list[dict[str, Any]]:
    """The correlation of each pair of underlyings, and the nearest valid matrix on demand."""
    shown = coupons.correlation_pairs(names, st.session_state.get(key_of(product, "pairs")))
    st.html('<div class="field-label">Correlation of the returns</div>')
    key = f"{key_of(product, 'pairs')}:{_version(product, 'pairs')}:{'|'.join(names)}"
    pairs = grid(key, CORRELATIONS, shown)
    st.session_state[key_of(product, "pairs")] = pairs
    st.caption("Type the correlation of each pair of underlyings.")
    if st.button("Use the nearest valid matrix", type="tertiary", key=key_of(product, "nearest")):
        st.session_state[key_of(product, "nearest-note")] = (
            "Replaced by the nearest valid correlation matrix (Higham)."
        )
        _replace(product, "pairs", coupons.nearest_pairs(names, pairs))
    note = st.session_state.pop(key_of(product, "nearest-note"), None)
    if note:
        st.caption(note)
    return coupons.pairs_to_rows(names, pairs)
