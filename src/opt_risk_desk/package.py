"""One trade's legs taken together as the order is priced: net per share of one package.

The order's limit is net per share of one unit, the gcd of the option contracts (and the stock
in lots of 100), as in `scenarios.limit_cost`. Two things here read the legs that way:

- `net_quote`: the package's bid, mid and ask from each option leg's own quote. Each leg counts
  r = quantity x multiplier / (100 x units), signed. Paying now takes each long leg at its ask
  and each short leg at its bid; receiving now the other way round; the mid is the legs' mids.
  A package that costs money at the mid is a debit and its three numbers are what you'd pay; one
  that brings money in is a credit and they are what you'd receive. Either way bid <= mid <= ask,
  a debit fills at once near its ask and a credit near its bid. Quotes are facts read off the
  market: nothing here prices a contract or says what a price is worth.
- `payoff_at_limit`: max loss, max gain and breakevens at expiry for a limit price, by
  `payoff.analyze` (exact, no market data). P&L at expiry depends only on what the whole
  package cost, so one leg carries the limit (`scenarios.limit_prices`) and the rest cost 0.

Options-only packages get a quote: a stock quote is often 15 minutes behind the option quotes,
so a net price mixing the two would put prices from different moments together.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from functools import reduce
from typing import Literal

from opt_risk_desk.market import MissingMarketData, quote_for
from opt_risk_desk.models import Leg, MarketSnapshot, OptionContract, OptionLeg
from opt_risk_desk.payoff import PayoffSummary, PricedLeg, UnsupportedStructure, analyze
from opt_risk_desk.scenarios import limit_prices

_CENT = Decimal("0.01")


@dataclass(frozen=True)
class NetQuote:
    effect: Literal["debit", "credit"] | None  # None when the mids net to exactly zero
    bid: Decimal  # per share of one package; for a credit, what you'd receive
    mid: Decimal  # rounded to the cent, half a cent up
    ask: Decimal
    as_of: datetime  # the oldest leg quote's time


def net_quote(legs: Sequence[Leg], snapshot: MarketSnapshot) -> NetQuote:
    """The package's bid, mid and ask now. Raises `UnsupportedStructure` for shares in the trade
    and `MissingMarketData` for a leg with no quote or a one-sided one, naming the contract."""
    options: list[OptionLeg] = []
    for leg in legs:
        if not isinstance(leg, OptionLeg):
            raise UnsupportedStructure("a net quote needs every leg to be an option")
        options.append(leg)
    if not options:
        raise UnsupportedStructure("a net quote needs an option leg")
    sizes = [abs(leg.quantity) * leg.contract.multiplier for leg in options]
    if any(size % 100 for size in sizes):
        raise UnsupportedStructure("an adjusted contract has no net quote per share")
    units = reduce(math.gcd, (size // 100 for size in sizes))
    pay = receive = mid = Decimal(0)
    times: list[datetime] = []
    for leg, size in zip(options, sizes, strict=True):
        try:
            quote = quote_for(snapshot, leg.contract).quote
        except MissingMarketData as exc:
            raise MissingMarketData(f"no quote for the {_name(leg.contract)}") from exc
        if quote.bid is None or quote.ask is None or quote.mid is None:
            raise MissingMarketData(f"no two-sided quote for the {_name(leg.contract)}")
        r = Decimal(size // (100 * units)) * (1 if leg.quantity > 0 else -1)
        pay += r * (quote.ask if r > 0 else quote.bid)
        receive += r * (quote.bid if r > 0 else quote.ask)
        mid += r * quote.mid
        times.append(quote.as_of)
    if mid < 0:  # a credit: what you'd receive, the least first
        effect: Literal["debit", "credit"] | None = "credit"
        bid, ask, mid = -pay, -receive, -mid
    else:
        effect = "debit" if mid > 0 else None
        bid, ask = receive, pay
    return NetQuote(
        effect=effect,
        bid=bid,
        mid=mid.quantize(_CENT, rounding=ROUND_HALF_UP),
        ask=ask,
        as_of=min(times),
    )


def _name(c: OptionContract) -> str:
    """E.g. "XYZ Nov 20 97 put"."""
    return f"{c.underlying} {c.expiry:%b} {c.expiry.day} {c.strike.normalize():f} {c.right.value}"


def payoff_at_limit(legs: Sequence[Leg], limit: Decimal, effect: Literal["debit", "credit"]) -> PayoffSummary:
    """Expiry numbers for the trade bought or sold at its net limit. Raises `UnsupportedStructure`
    for what the engine refuses (two expiries, adjusted contracts, stock not in lots of 100)."""
    prices = limit_prices(legs, [Decimal(0)] * len(legs), limit, effect)
    return analyze([PricedLeg(leg, price) for leg, price in zip(legs, prices, strict=True)])
