# opt-risk-desk

A project: options pricing, payoff and scenario risk in Python.

- American option pricing on a Leisen-Reimer tree, with discrete cash dividends, and implied
  volatility solved from quotes.
- Payoff at expiry for multi-leg positions: maximum loss and gain (bounded or unbounded),
  breakevens, and two-expiry spreads.
- Grouping of held legs into named strategies.
- Scenario views: a price and volatility grid, stress cases, earnings moves, and
  risk-neutral odds from option prices.

Money is `Decimal`; volatilities and moves are float fractions (0.30 = 30%).

## Development

    uv sync
    uv run ruff check && uv run ruff format --check
    uv run pyright
    uv run pytest

## License

Apache License 2.0. See LICENSE.
