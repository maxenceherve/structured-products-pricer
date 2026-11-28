"""Every page of the site, with its address: the home page, the finder, one page per product."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from web import registry
from web.registry import Product

HOME = "home"
FINDER = "finder"


def _home() -> None:
    from web.view import home

    home.show()


def _finder() -> None:
    from web.view import finder

    finder.show()


def _product(product: Product) -> Callable[[], None]:
    def show() -> None:
        from web.view import product as page

        page.show(product)

    show.__name__ = product.slug.replace("-", "_")  # Streamlit names a page by its function
    return show


def all_pages() -> dict[str, st.Page]:
    """The pages by key: ``home``, ``finder`` and the slug of each product."""
    pages = {
        HOME: st.Page(_home, title="Structured Products Pricer", default=True),
        FINDER: st.Page(_finder, title="Find a product", url_path=FINDER),
    }
    for p in registry.PRODUCTS:
        pages[p.slug] = st.Page(_product(p), title=p.name, url_path=p.slug)
    return pages


def page(key: str) -> st.Page:
    """The page of a key, as registered in this run."""
    pages: dict[str, st.Page] = st.session_state["pages"]
    return pages[key]
