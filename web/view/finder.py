"""Product finder: say what you expect and what you accept, get the products that fit.

The main products of the site are scored with transparent rules (:mod:`spricer.finder`), each
point explained. An educational tool, not investment advice.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from spricer.finder import Objective, Profile, Recommendation, View, VolView, recommend
from web import registry
from web.html import md, number, table
from web.thumbnails import payoff_data_uri
from web.view import pages

TOP = 3
MAX_SCORE = 7.5  # 4 (view) + 1.5 (objective) + 1 (volatility) + 0.5 (horizon) + headroom
HORIZONS = {0.5: "6 months", 1.0: "1 year", 2.0: "2 years", 3.0: "3 years", 5.0: "5 years"}
HORIZONS |= {7.0: "7 years", 10.0: "10 years"}
LOSSES = {x: f"{x:g} %" for x in (0.0, 10.0, 20.0, 30.0, 50.0, 100.0)}
QUESTIONS = ("a market view", "a view on volatility", "a horizon", "a largest loss", "a return")


def show() -> None:
    """The questions on the left, the products that fit on the right."""
    st.html(
        '<h1 class="product-title">Find a product</h1><p class="product-description">Say what '
        "you expect and what you can accept: the main products of the site are ranked against "
        "your answers, each point explained. An educational tool, not investment advice.</p>"
    )
    left, right = st.columns([4, 8], gap="large")
    with left, st.container(key="terms-card"):
        st.markdown("##### What do you expect?")
        view = _choice("Market view", [v.value for v in View], "finder-view")
        vol = _choice("Volatility", [v.value for v in VolView], "finder-vol")
        horizon = _choice("Horizon", list(HORIZONS), "finder-horizon", HORIZONS)
        st.divider()
        st.markdown("##### What can you accept?")
        loss = _choice(
            "Largest loss of capital you accept at maturity", list(LOSSES), "finder-loss", LOSSES
        )
        barrier = st.toggle(
            "I accept a barrier: protected unless it is breached", key="finder-barrier"
        )
        objective = _choice("You want", [o.value for o in Objective], "finder-objective")
    with right:
        results(view, vol, horizon, loss, barrier, objective)


def _choice(label: str, options: list[Any], key: str, names: dict[Any, str] | None = None) -> Any:
    """Answers as pills; none is chosen before the user does."""
    return st.pills(
        label,
        options,
        key=key,
        format_func=(lambda v: names[v]) if names else str,
        persist_state="session",
    )


def missing_answers(*answers: Any) -> list[str]:
    """The questions still to answer, in words."""
    return [q for q, a in zip(QUESTIONS, answers, strict=True) if a is None]


def results(
    view: str | None,
    vol: str | None,
    horizon: float | None,
    loss: float | None,
    barrier: bool,
    objective: str | None,
) -> None:
    """The products that fit the answers, once the five questions are answered."""
    st.markdown("##### Products that fit")
    missing = missing_answers(view, vol, horizon, loss, objective)
    if missing:
        st.html(
            f'<div class="finder-prompt">Answer the questions to see the products that fit: '
            f"{len(missing)} of {len(QUESTIONS)} left. Still to choose: "
            f"{', '.join(missing)}.</div>"
        )
        return
    profile = Profile(
        View(str(view)),
        float(str(loss)),
        Objective(str(objective)),
        VolView(str(vol)),
        float(str(horizon)),
        bool(barrier),
    )
    ranked = recommend(profile)
    for rank, r in enumerate(ranked[:TOP], start=1):
        recommendation(r, rank, profile)
    st.markdown(f"##### The {len(ranked)} products, ranked")
    st.html(ranking(ranked))
    st.caption(
        "Points: up to 4 for the view, 1.5 for the objective, ±1 for volatility, +0.5/−1 for "
        "the horizon, −0.5 for much more protection than needed, −10 when the product can lose "
        "more than you accept (greyed out)."
    )


def prefill(profile: Profile) -> dict[str, str]:
    """The terms the answers set on a product's page: maturity, protection, buffer.

    The horizon sets the maturity; the largest loss accepted sets the capital protection of a
    protected note (100 % minus the loss) and the level of a buffer (the loss itself). A page
    applies only the terms its product has.
    """
    terms = {"maturity": f"{profile.horizon:g}"}
    if profile.max_loss < 100.0:
        terms["protection"] = f"{100.0 - profile.max_loss:g}"
    if 0.0 < profile.max_loss < 100.0:
        terms["buffer"] = f"{profile.max_loss:g}"
    return terms


def recommendation(r: Recommendation, rank: int, profile: Profile) -> None:
    """One product that fits: its payoff, how well it fits and why, and a link to price it."""
    card = r.card
    product = registry.find(registry.slugify(card.name))
    assert product is not None  # every card is a product of the site
    fit = max(0.0, min(1.0, r.score / MAX_SCORE))
    lines = [f'<div class="finder-line ok">{md(x)}</div>' for x in r.reasons]
    lines += [f'<div class="finder-line warn">{md(x)}</div>' for x in r.warnings]
    with st.container(key=f"finder-card-{rank}"):
        image, text = st.columns([1, 3])
        image.html(f'<img class="finder-payoff" src="{payoff_data_uri(product)}" alt="">')
        with text:
            st.html(
                f'<div><span class="finder-name">{rank}. {card.name}</span>'
                f'<span class="family-badge">{card.page}</span></div>'
            )
            st.progress(fit, text=f"Fit {100 * fit:.0f} %")
            st.html(f'<div class="finder-lines">{"".join(lines)}</div>')
            st.page_link(
                pages.page(product.slug),
                label=f"Price the {card.name.lower()}",
                icon=":material/arrow_forward:",
                query_params=prefill(profile),
            )


def ranking(ranked: list[Recommendation]) -> str:
    """Every ranked product with its points: a narrow table beside the questions."""
    rows = [
        [str(rank), r.card.name, r.card.page, number(r.score, 1), r.card.protection_text]
        for rank, r in enumerate(ranked, start=1)
    ]
    # products that can lose more than accepted are greyed out
    greyed = ["ranking-out" if r.score < 0 else "" for r in ranked]
    header = ["#", "Product", "Family", "Points", "Protection"]
    return table(header, rows, row_classes=greyed, kind="ranking-table")
