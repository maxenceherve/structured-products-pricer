"""Around every page: the style, the top bar, the market data panel and the button back up."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from web import figures
from web.market import MATURITY, MarketData, default_data, funding_bp, strike_field
from web.view import pages
from web.view.grid import Column, grid
from web.view.state import market_data, market_of, set_market_data

ASSETS = Path(__file__).resolve().parent.parent / "assets"
FONTS = (
    "https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600"
    "&family=IBM+Plex+Serif:ital,wght@0,500;0,600;1,400&display=swap"
)

# Back to the top: a round button shows once the page is scrolled, a click goes back up.
BACK_TO_TOP = """
<script>
(function () {
  if (window.__backToTop) { return; }
  window.__backToTop = true;
  const button = document.createElement("button");
  button.className = "to-top";
  button.title = "Back to the top";
  button.innerHTML = "&#8593;";
  document.body.appendChild(button);
  const main = '[data-testid="stMain"]';
  const scroller = () => document.querySelector(main) || document.scrollingElement;
  document.addEventListener("scroll", () => {
    button.classList.toggle("shown", scroller().scrollTop > 500 || window.scrollY > 500);
  }, true);
  button.addEventListener("click", () => {
    scroller().scrollTo({top: 0, behavior: "smooth"});
    window.scrollTo({top: 0, behavior: "smooth"});
  });
})();
</script>
"""


def style() -> None:
    """The fonts and the style sheet of the site, then the button back to the top."""
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    st.html(f'<link href="{FONTS}" rel="stylesheet"><style>{css}</style>')
    st.html(BACK_TO_TOP, unsafe_allow_javascript=True)


def top_bar() -> str:
    """The logo, the search box, the product finder and the market data; returns the search."""
    with st.container(key="top-bar", horizontal=True, vertical_alignment="center", gap="small"):
        with st.container(key="brand", width="content"):
            st.page_link(
                pages.page(pages.HOME), label="Structured Products", icon=":material/show_chart:"
            )
        query = st.text_input(
            "Search",
            key="search",
            placeholder="Search a product: call spread, autocall, shark...",
            label_visibility="collapsed",
        )
        with st.container(key="finder-link", width="content"):
            st.page_link(
                pages.page(pages.FINDER),
                label="Find a product for my view",
                icon=":material/explore:",
            )
        if st.button("Market data", icon=":material/settings:", key="market-button"):
            market_panel()
    return query.strip()


def market_strip() -> None:
    """The session market under a product's title: each figure with its name."""
    data = market_data()
    try:
        market = market_of(data)
    except ValueError as exc:
        st.error(f"The market data are invalid: {exc}")
        return
    atm = 100.0 * float(market.vol.vol(market.spot, 1.0))
    items = (
        ("Spot", f"{market.spot:,.2f}".replace(",", " ")),
        ("Rate", f"{100 * market.rate:.2f} %"),
        ("Dividend", f"{100 * market.dividend_yield:.2f} %"),
        ("Funding spread", f"{funding_bp(data):g} bp"),
        ("ATM volatility, 1 year", f"{atm:.2f} %"),
    )
    with st.container(key="market-strip", horizontal=True, vertical_alignment="center"):
        st.html(
            '<div class="market-strip">'
            + "".join(
                f'<span class="market-item"><span class="market-label">{label}</span>'
                f'<span class="market-value">{value}</span></span>'
                for label, value in items
            )
            + "</div>"
        )
        if st.button("Change the market data", type="tertiary", key="market-link"):
            market_panel()


@st.dialog("Market data", width="large", on_dismiss="rerun")
def market_panel() -> None:
    """The market panel, over the page: the page shows the new market once it is closed."""
    market_form()


def market_form() -> None:
    """The market of the whole site: spot, rates, funding and the implied volatility grid."""
    data = dict(market_data())
    st.caption(
        "One market for the whole site: today's spot, rates, the issuer's funding spread over "
        "the risk-free rate (it discounts the notes' cash flows) and the implied volatility grid "
        "(strikes in % of spot, volatilities in points)."
    )
    cols = st.columns(4)
    inputs = (
        ("spot", "Spot", 1.0),
        ("rate_pct", "Rate (%)", 0.25),
        ("dividend_pct", "Dividend (%)", 0.25),
        ("funding_bp", "Funding (bp)", 5.0),
    )
    version = st.session_state.get("market-version", 0)  # new inputs after a reset
    for column, (name, label, step) in zip(cols, inputs, strict=True):
        key = f"market-{name}-{version}"
        st.session_state.setdefault(key, float(data.get(name) or 0.0))
        data[name] = column.number_input(label, key=key, step=step, format="%g")
    st.markdown("###### Implied volatility (%)")
    st.caption(
        "Type in any cell to change the grid to your needs: one maturity a row, one strike a "
        "column. Every page prices on this surface."
    )
    columns = [Column(MATURITY, "Maturity (y)", 96, step=0.25)]
    columns += [Column(strike_field(k), f"{k:g}%", 62) for k in data["strikes_pct"]]
    data["rows"] = grid(f"vol:{version}", columns, data["rows"])
    if data != market_data():
        set_market_data(data)
    # the charts take a moment to draw: a spinner shows under them until they are there
    with st.container(key="market-charts"):
        with st.spinner("Drawing the skew and the volatility surface..."):
            status, smile, surface = market_view(data)
        kind, message = status
        getattr(st, kind)(message)
        if smile is not None:
            st.plotly_chart(smile, config={"displayModeBar": False}, theme=None)
            st.plotly_chart(surface, config={"displaylogo": False}, theme=None)
    left, right = st.columns(2)
    if left.button("Reset to the default market", type="tertiary"):
        set_market_data(default_data())
        st.session_state["market-version"] = st.session_state.get("market-version", 0) + 1
        st.rerun()
    if right.button("Done", type="primary", width="stretch"):
        st.rerun()


def market_view(data: MarketData) -> tuple[tuple[str, str], Any, Any]:
    """Whether the market holds (and has no arbitrage), its skew and its surface."""
    try:
        market = market_of(data)
    except ValueError as exc:
        return ("error", str(exc)), None, None
    surface = market.vol
    if hasattr(surface, "check_arbitrage") and not surface.check_arbitrage().is_arbitrage_free:
        status = (
            "warning",
            "The surface has static arbitrage (negative density or decreasing total variance): "
            "prices still compute, but check the grid.",
        )
    else:
        status = ("success", "No static arbitrage.")
    return status, figures.smile_figure(market), figures.surface_figure(market)
