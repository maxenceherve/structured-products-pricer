"""An editable table in the site's style: a ledger whose cells can be typed in.

Used for the implied volatility grid of the market panel, and for the underlyings and their
correlations on the coupon note pages. Each cell is an input; the header and the rules are drawn
as in the other tables of the site.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import streamlit as st


@dataclass(frozen=True)
class Column:
    """A column: its field in the rows, its title, its width, and what can be typed in it.

    ``kind`` is "number", "text", or "fixed" (shown, not typed).
    """

    field: str
    label: str
    width: int = 72
    kind: str = "number"
    step: float = 0.5
    low: float | None = None
    high: float | None = None


def css_key(key: str) -> str:
    """A key usable as a CSS class name (Streamlit turns a container key into a class)."""
    return re.sub(r"[^a-zA-Z0-9-]", "-", key)


def grid(key: str, columns: list[Column], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Draw the table and return its rows as typed (an empty number is None)."""
    typed = []
    with st.container(key=f"grid-{css_key(key)}"):
        with st.container(horizontal=True, gap=None, key=f"gridhead-{css_key(key)}"):
            for c in columns:
                side = "" if c.kind == "number" else " grid-left"
                st.html(f'<div class="grid-head{side}">{c.label}</div>', width=c.width)
        for i, row in enumerate(rows):
            with st.container(horizontal=True, gap=None, key=f"gridrow-{css_key(key)}-{i}"):
                typed.append({c.field: _cell(key, i, c, row.get(c.field)) for c in columns})
    return typed


def _cell(key: str, row: int, c: Column, value: Any) -> Any:
    """One cell: a fixed text, or an input that starts from the row's value."""
    if c.kind == "fixed":
        st.html(f'<div class="grid-fixed">{value}</div>', width=c.width)
        return value
    cell = f"{key}:{row}:{c.field}"
    if c.kind == "text":
        st.session_state.setdefault(cell, "" if value is None else str(value))
        return st.text_input(c.label, key=cell, label_visibility="collapsed", width=c.width)
    st.session_state.setdefault(cell, None if value is None else float(value))
    return st.number_input(
        c.label,
        key=cell,
        step=c.step,
        min_value=c.low,
        max_value=c.high,
        format="%g",
        label_visibility="collapsed",
        width=c.width,
    )
