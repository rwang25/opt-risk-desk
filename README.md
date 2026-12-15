# opt-risk-desk

A project: options pricing, payoff and scenario risk in Python.

Give it a set of option legs (and shares) on one underlying, and it tells you what the position
can lose and gain, where it breaks even, and how it behaves when the stock and its volatility
move. Every number is reproducible from its inputs: no network calls, no randomness, no state.

## What it does

| Area | Module | What you get |
| --- | --- | --- |
| Payoff at expiry | `payoff` | Exact max loss and max gain (bounded, or unbounded with the slope), breakevens, where the worst case happens, and the stretches of stock price that win or lose. Calendars and diagonals are held to the later expiry with every way the front legs can settle. No model involved. |
| Pricing | `pricing` | American options on a Leisen-Reimer tree with discrete cash dividends (escrowed model), a Cox-Ross-Rubinstein reference tree, Black-Scholes, and implied volatility for one contract or a whole strip of strikes. |
| Market inputs | `market`, `rates`, `dividends`, `earnings`, `calendar` | Spot implied from put-call parity when the stock quote is stale, a volatility curve solved from out-of-the-money mids, a rate per expiry from a curve, projected dividends, the implied earnings move, and NYSE trading days and session closes. |
| Scenarios | `scenarios`, `vol` | A grid of -2 to +2 standard deviations of the implied move, right away and over 5 trading days, under low, middle and high volatility responses; stress rows (gap, largest daily move, earnings); risk-neutral odds from option prices; dollar sensitivities; and a bad-week and stress loss. |
| Positions | `grouping` | Broker position lines grouped into named strategies (verticals, condors, straddles, covered calls, calendars and more). |
| Account roll-up | `account` | Bad-week and stress loss per underlying and for the account, with every leg on one stock repriced at the same scenario points. |
| Against holdings | `incremental`, `closing` | The risk a trade adds against shares already held (covered calls), and what a closing trade or roll changes in the positions it touches. |
| Order prices | `package` | A multi-leg order's net bid, mid and ask from its legs' quotes, and its expiry numbers at a limit price. |

Conventions: money is `Decimal` (dollars, exact); volatilities, moves and odds are float fractions
(0.30 = 30%); quantities are signed (long positive, short negative); options in contracts, stock in
shares; losses are positive dollars. Odds are risk-neutral, implied by option prices, not
forecasts. A stress loss is not a maximum.

## Examples

Payoff at expiry of an iron condor, no market data needed:

```python
from datetime import date
from decimal import Decimal as D

from opt_risk_desk.models import OptionContract, OptionLeg, Right
from opt_risk_desk.payoff import PricedLeg, analyze


def leg(right: Right, strike: str, qty: int) -> OptionLeg:
    expiry = date(2026, 11, 20)
    code = "C" if right is Right.CALL else "P"
    contract = OptionContract(
        occ_symbol=f"XYZ   {expiry:%y%m%d}{code}{int(D(strike) * 1000):08d}",
        underlying="XYZ",
        right=right,
        strike=D(strike),
        expiry=expiry,
    )
    return OptionLeg(contract=contract, quantity=qty)


condor = [  # entry prices per share
    PricedLeg(leg(Right.PUT, "90", 1), D("0.60")),
    PricedLeg(leg(Right.PUT, "95", -1), D("1.40")),
    PricedLeg(leg(Right.CALL, "105", -1), D("1.30")),
    PricedLeg(leg(Right.CALL, "110", 1), D("0.50")),
]
summary = analyze(condor)
summary.max_loss    # Bounded(amount=Decimal("340.00"))
summary.max_gain    # Bounded(amount=Decimal("160.00"))
summary.breakevens  # [Decimal("93.40"), Decimal("106.60")]
```

Pricing and implied volatility:

```python
from opt_risk_desk.pricing import american_price, implied_vol

price = float(american_price(100.0, 95.0, 30 / 365, 0.04, 0.25, "put").item())  # 0.9021
implied_vol(price, 100.0, 95.0, 30 / 365, 0.04, "put")                         # 0.25
```

A scenario view needs a `MarketSnapshot` (the stock quote, the option chain, rates and
dividends). `tests/synthetic.py` builds one from a known volatility surface:

```python
from opt_risk_desk.models import Right, ScenarioInputs, TradeSpec
from opt_risk_desk.scenarios import build_scenario_view
from tests.synthetic import NOW, leg, snapshot

trade = TradeSpec(account_id="demo", legs=[leg(Right.PUT, 95, -1), leg(Right.PUT, 90, 1)], order_type="market")
view = build_scenario_view(ScenarioInputs(trade=trade, market=[snapshot()], events=[], now=NOW))
view.max_loss       # exact, at expiry
view.bad_week_loss  # worst grid loss under low, middle and high volatility
view.rows           # every scenario row, with P&L and odds
```

## How it is tested

- `tests/golden`: hand-worked payoffs that must match to the cent, each checked against brute
  force over a fine price grid.
- `tests/property`: Hypothesis properties for pricing and grouping, and the pricers against
  QuantLib (a test-only dependency).

## Development

Python 3.13 and [uv](https://docs.astral.sh/uv/):

    uv sync
    uv run ruff check && uv run ruff format --check
    uv run pyright
    uv run pytest

## License

Apache License 2.0. See LICENSE.
