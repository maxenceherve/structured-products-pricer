# Structured Products Pricer

A web app to price options and structured products on one volatility smile, and to see what
they are made of: the payoff, the bricks, the Greeks and the hedge.

![The gallery of products](docs/home.png)

![A bonus note priced, then its bricks, Greeks and hedge](docs/demo.gif)

## What you can do

- **Pick a product** among 56, from a call to a Phoenix autocall, or let the **product finder**
  suggest some from your market view.
- **Set its terms** and click **Price**: the price and the five Greeks.
- **Payoff**: what it pays at maturity, with the breakevens.
- **Decomposition**: the bricks it is built from (bond, options, digitals, barriers), adding up
  to the price.
- **Greeks**: what each one means today, and how it moves with the underlying.
- **Hedging**: the shares, and a listed option for the gamma, that neutralise the position.
- **Market data**: change the spot, the rates or the volatility surface for the whole site.

![A product page](docs/product.png)

## The products

| Family | Products | Priced by |
|---|---|---|
| Options & strategies | calls, puts, spreads, straddles, butterflies, condors, digitals… | closed forms |
| Barrier options | knock-in and knock-out options, shark warrants | closed forms |
| Capital protection | participation, shark, bonus, twin-win and digital coupon notes | closed forms |
| Participation certificates | outperformance, bonus, twin-win, airbag, buffer, sprint… | closed forms |
| Yield enhancement | discount certificate, reverse convertibles | Monte Carlo |
| Autocallables | autocallable reverse convertibles, Athena, Phoenix | Monte Carlo |

## Run it

```bash
git clone https://github.com/maxenceherve/structured-products-pricer.git
cd structured-products-pricer
uv run --extra web streamlit run streamlit_app.py
```

The app opens at http://localhost:8501.

## Layout

```
streamlit_app.py   the app: top bar and pages
web/view/          the pages: home, product finder, product page, market data
web/               what the pages show: products, payoffs, charts, hedge, solver
src/spricer/       the pricing library: Black-Scholes, barriers, volatility surface, Monte Carlo
tests/             the tests
```

> Educational project. Market data are synthetic or typed by the user. Nothing here is
> investment advice.

[MIT](LICENSE) — Maxence Hervé.
