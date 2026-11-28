"""The home page: every product by family, each drawn by the shape of its payoff."""

from __future__ import annotations

import streamlit as st

from web import registry
from web.registry import Product
from web.thumbnails import payoff_data_uri
from web.view import pages


def show() -> None:
    """The title, the families to jump to, then the gallery."""
    st.html(
        '<div class="hero"><h1 class="hero-title">Structured Products Pricer</h1>'
        '<p class="hero-text">Price options and structured products on your own volatility '
        "smile: the payoff, the bricks, the Greeks and what they mean, and the hedge of each "
        'of them.</p><div class="hero-label">Jump to a family</div>'
        f'<nav class="hero-shapes">{"".join(_family(f) for f in registry.FAMILIES)}</nav></div>'
    )
    gallery()


def _family(family: str) -> str:
    """A family as a button: the payoff of its first product, its name, how many products."""
    members = [p for p in registry.PRODUCTS if p.family == family]
    return (
        f'<a class="hero-shape" href="#{registry.slugify(family)}" target="_self">'
        f'<img src="{payoff_data_uri(members[0])}" alt="">'
        f'<span class="hero-shape-name">{family}</span>'
        f'<span class="hero-shape-count">{len(members)} products &#8595;</span></a>'
    )


def gallery(query: str | None = None) -> None:
    """Every product matching ``query``, by family and group, four per row."""
    products = registry.matching(query)
    if not products:
        st.caption("No product matches this search.")
    for family in registry.FAMILIES:
        members = [p for p in products if p.family == family]
        if not members:
            continue
        st.html(
            f'<h2 class="family-title" id="{registry.slugify(family)}">{family}</h2>'
            f'<p class="family-blurb">{registry.FAMILY_BLURBS[family]}</p>'
        )
        for group in dict.fromkeys(p.group for p in members):
            if group:
                st.html(f'<h5 class="group-title">{group}</h5>')
            row = [p for p in members if p.group == group]
            for start in range(0, len(row), 4):
                columns = st.columns(4)
                for column, product in zip(columns, row[start : start + 4], strict=False):
                    with column:
                        card(product)


def card(product: Product) -> None:
    """A gallery card: the shape of the payoff and the product's name, all of it a link."""
    with st.container(key=f"card-{product.slug}"):
        st.html(f'<img class="card-payoff" src="{payoff_data_uri(product)}" alt="">')
        st.page_link(pages.page(product.slug), label=product.name)
