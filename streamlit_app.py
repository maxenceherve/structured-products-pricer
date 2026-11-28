"""Structured Products Pricer: ``streamlit run streamlit_app.py``.

Every page shares the top bar (logo, search, product finder, market data). A search shows the
matching products wherever you are; otherwise the page of the address is shown.
"""

from __future__ import annotations

import streamlit as st

from web.view import chrome, home, pages

st.set_page_config(
    page_title="Structured Products Pricer",
    page_icon="web/assets/icon.svg",
    layout="wide",
    initial_sidebar_state="collapsed",
)
chrome.style()
all_pages = pages.all_pages()
st.session_state["pages"] = all_pages
current = st.navigation(list(all_pages.values()), position="hidden")

# leave the search when the user opens another page: the page, not the results, is shown
if st.session_state.get("last-page") != current.url_path:
    st.session_state["last-page"] = current.url_path
    st.session_state["search"] = ""

query = chrome.top_bar()
if query:
    home.gallery(query)
else:
    current.run()
