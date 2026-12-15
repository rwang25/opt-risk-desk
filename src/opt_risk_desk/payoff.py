"""Model-free numbers at expiry: max loss, max gain, breakevens.

The payoff at expiry of any single-expiry position is piecewise linear in the
stock price, with kinks only at the strikes. That makes every number here exact:

1. Collect the kinks: every strike, plus 0.
2. Evaluate total P&L at each kink: intrinsic values of the option legs, stock legs
   marked at the kink price, minus what was paid (plus what was received) at entry.
3. Slope above the top strike = 100 * (net call contracts) + net shares.
   - slope < 0: max loss is Unbounded(from_price=top strike, per_dollar=-slope).
   - slope > 0: max gain is Unbounded(from_price=top strike, per_dollar=slope).
4. Otherwise max loss / max gain are the min / max over the kinks (P&L is linear
   between kinks, so extremes sit on them). The price 0 covers stock-to-zero cases.
5. Breakevens: zero crossings of the linear pieces, including the piece above the
   top strike when its slope is non-zero.
6. Stretches: cut the prices at every strike and breakeven. Within each piece the P&L is
   linear and keeps its sign, so the piece's middle (one dollar up for the open top piece)
   says gain or loss, and a flat piece at the max gain or max loss is that maximum. Joining
   neighbours of the same kind leaves at most one stretch per change in outcome.
7. Where the worst happens (a bounded max loss only): the kinks whose P&L is the minimum,
   joined into runs. A run reaching the top strike runs on above it when the slope there is
   zero. The premium shifts every price's P&L alike, so the legs alone decide it.

Two expiries (calendars and diagonals). Held to the later expiry,
the front legs settle when they expire: each one in the money at the front expiry is exercised
or assigned into shares at its strike (a call +100 per long contract, a put -100), and those
shares are held with the later legs. Which front legs settle into shares depends only on where
the stock is at the front expiry against the front strikes, so every stretch between two front
strikes is one "settlement": its P&L at the later expiry is a single-expiry payoff of the later
legs plus the delivered shares at their strikes, less what the front legs cost. Exactly at a
front strike a leg there finishes worth nothing and may or may not be exercised or assigned, so
each of those choices is a settlement too. Any front price and any later price can both happen,
so the max loss and max gain are the worst and best over every settlement, each found exactly as
above. No model value enters: the numbers hold whatever the later legs are worth at the front
expiry. Breakevens and the payoff's stretches need the later legs' value at the front expiry,
which only a model gives, so they are left to the scenario view (`ScenarioView.front_expiry`);
here they are empty. Three or more expiries are refused.

Golden cases live in tests/golden/cases.py and define "correct" for this module.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal
from itertools import groupby, pairwise, product

from opt_risk_desk.models import Amount, Bounded, Leg, OptionLeg, OutcomeKind, Right, StockLeg, Unbounded


class UnsupportedStructure(Exception):
    """Raised for structures this module doesn't handle, such as three or more expiries."""


@dataclass(frozen=True)
class PricedLeg:
    leg: Leg
    price: Decimal  # entry price per share: premium for options, cost for stock


@dataclass(frozen=True)
class PayoffSummary:
    max_loss: Amount  # positive dollars when bounded
    max_gain: Amount
    breakevens: list[Decimal]  # ascending
    net_premium: Decimal  # option legs only: + credit received, - debit paid


def analyze(legs: Sequence[PricedLeg], dividends_between: Decimal = Decimal(0)) -> PayoffSummary:
    """Return exact model-free numbers for one position on one expiry, or on two held to the
    later one (see the module docstring). `dividends_between` is the cash per share of the
    dividends going ex after the front expiry and by the later one: owed on the shares the position
    is net short between the two (its stock legs plus what in-the-money front legs deliver), never
    credited when it is net long, as on one expiry (where a dividend received isn't counted, and
    held shares get it whether or not the options are traded). Ignored on one expiry."""
    _check_supported(legs)
    if is_two_expiry([p.leg for p in legs]):
        return _analyze_two_expiries(legs, dividends_between)
    kinks = sorted({Decimal(0)} | {p.leg.contract.strike for p in legs if isinstance(p.leg, OptionLeg)})
    pnl = [pnl_at(legs, k) for k in kinks]
    top, top_pnl = kinks[-1], pnl[-1]
    slope = slope_above_top(legs)

    worst, best = min(pnl), max(pnl)
    max_loss: Amount = (
        Unbounded(from_price=top, per_dollar=-slope) if slope < 0 else Bounded(amount=max(_ZERO, -worst))
    )
    max_gain: Amount = (
        Unbounded(from_price=top, per_dollar=slope) if slope > 0 else Bounded(amount=max(_ZERO, best))
    )

    crossings: set[Decimal] = {k for k, v in zip(kinks, pnl, strict=True) if v == 0}
    for (a, fa), (b, fb) in pairwise(zip(kinks, pnl, strict=True)):
        if fa * fb < 0:
            crossings.add(a + (b - a) * fa / (fa - fb))
    if slope != 0 and top_pnl * slope < 0:
        crossings.add(top - top_pnl / slope)
    breakevens = sorted({_cents(x) for x in crossings})

    return PayoffSummary(
        max_loss=max_loss, max_gain=max_gain, breakevens=breakevens, net_premium=net_premium(legs)
    )


def is_two_expiry(legs: Sequence[Leg]) -> bool:
    """True when the option legs sit on more than one expiry (`analyze` refuses more than two)."""
    return len({leg.contract.expiry for leg in legs if isinstance(leg, OptionLeg)}) > 1


def front_expiry(legs: Sequence[Leg]) -> date:
    """The earliest option expiry among the legs."""
    return min(leg.contract.expiry for leg in legs if isinstance(leg, OptionLeg))


def later_expiry(legs: Sequence[Leg]) -> date:
    """The last option expiry among the legs (the only one for a single-expiry position)."""
    return max(leg.contract.expiry for leg in legs if isinstance(leg, OptionLeg))


@dataclass(frozen=True)
class Settlement:
    """One way the front legs can settle: the later legs and the shares the front legs deliver
    (priced at their strikes), held to the later expiry, plus `cash` (minus what the front legs
    cost, plus what they took in). `pnl` at a later price is `pnl_at(legs, price) + cash`."""

    legs: list[PricedLeg]
    cash: Decimal

    def pnl(self, price: Decimal) -> Decimal:
        return pnl_at(self.legs, price) + self.cash


def settlements(legs: Sequence[PricedLeg], dividends_between: Decimal = Decimal(0)) -> list[Settlement]:
    """Every way a two-expiry position's front legs can settle at the front expiry. Between (and
    beyond) the front strikes the stock decides: a call settles into shares above its strike, a
    put below it. Exactly at a strike, a leg there is worth nothing either way and may or may not
    be exercised (the holder's choice, or the assigner's), so every combination of the legs at
    that strike is one more way."""
    front = front_expiry([p.leg for p in legs])
    early = [p for p in legs if isinstance(p.leg, OptionLeg) and p.leg.contract.expiry == front]
    rest = [p for p in legs if not (isinstance(p.leg, OptionLeg) and p.leg.contract.expiry == front)]
    symbol = next(p.leg.contract.underlying for p in early if isinstance(p.leg, OptionLeg))
    strikes = sorted({p.leg.contract.strike for p in early if isinstance(p.leg, OptionLeg)})
    between = [strikes[0] / 2, *((a + b) / 2 for a, b in pairwise(strikes)), strikes[-1] + 1]
    cash = -sum(
        (p.leg.quantity * p.leg.contract.multiplier * p.price for p in early if isinstance(p.leg, OptionLeg)),
        _ZERO,
    )
    choices: list[list[PricedLeg]] = []  # the front legs that settle into shares, one list per way
    for at in between:
        choices.append([p for p in early if _in_the_money(p, at)])
    for k in strikes:
        settled = [p for p in early if _in_the_money(p, k)]
        at_k = [p for p in early if isinstance(p.leg, OptionLeg) and p.leg.contract.strike == k]
        for picks in product((False, True), repeat=len(at_k)):
            choices.append(settled + [p for p, pick in zip(at_k, picks, strict=True) if pick])
    out: list[Settlement] = []
    for chosen in choices:
        delivered: list[PricedLeg] = []
        for p in chosen:
            leg = p.leg
            assert isinstance(leg, OptionLeg)
            c = leg.contract
            shares = leg.quantity * c.multiplier if c.right is Right.CALL else -leg.quantity * c.multiplier
            delivered.append(PricedLeg(StockLeg(symbol=symbol, quantity=shares), c.strike))
        held = sum(p.leg.quantity for p in [*rest, *delivered] if isinstance(p.leg, StockLeg))
        out.append(Settlement(legs=[*rest, *delivered], cash=cash + min(0, held) * dividends_between))
    return out


def _in_the_money(p: PricedLeg, price: Decimal) -> bool:
    leg = p.leg
    assert isinstance(leg, OptionLeg)
    k = leg.contract.strike
    return price > k if leg.contract.right is Right.CALL else price < k


def _analyze_two_expiries(legs: Sequence[PricedLeg], dividends_between: Decimal) -> PayoffSummary:
    """Worst and best over every settlement (module docstring), each exact on its kinks: 0 and
    the later strikes. Unbounded when any settlement's slope above the top later strike is not
    zero; then the steepest one is reported, from that strike (0 when there are no later options
    left: shares alone)."""
    last = later_expiry([p.leg for p in legs])
    later = [
        p.leg.contract.strike for p in legs if isinstance(p.leg, OptionLeg) and p.leg.contract.expiry == last
    ]
    kinks = sorted({_ZERO, *later})
    top = kinks[-1]
    worst: Decimal | None = None
    best: Decimal | None = None
    down, rise = _ZERO, _ZERO
    for s in settlements(legs, dividends_between):
        values = [s.pnl(k) for k in kinks]
        worst = min(values) if worst is None else min(worst, *values)
        best = max(values) if best is None else max(best, *values)
        slope = slope_above_top(s.legs)
        down, rise = min(down, slope), max(rise, slope)
    assert worst is not None and best is not None
    max_loss: Amount = (
        Unbounded(from_price=top, per_dollar=-down) if down < 0 else Bounded(amount=max(_ZERO, -worst))
    )
    max_gain: Amount = (
        Unbounded(from_price=top, per_dollar=rise) if rise > 0 else Bounded(amount=max(_ZERO, best))
    )
    return PayoffSummary(max_loss=max_loss, max_gain=max_gain, breakevens=[], net_premium=net_premium(legs))


@dataclass(frozen=True)
class Stretch:
    kind: OutcomeKind
    low: Decimal  # 0 for the lowest stretch
    high: Decimal | None  # None for the top stretch


def stretches(legs: Sequence[PricedLeg]) -> list[Stretch]:
    """Stock prices at expiry, low to high, split where the position's outcome changes. Empty for a
    two-expiry position: where it gains at the front expiry depends on the later legs' value then."""
    if is_two_expiry([p.leg for p in legs]):
        return []
    summary = analyze(legs)
    best = summary.max_gain.amount if summary.max_gain.kind == "bounded" else None
    worst = summary.max_loss.amount if summary.max_loss.kind == "bounded" else None
    strikes = {p.leg.contract.strike for p in legs if isinstance(p.leg, OptionLeg)}
    edges = sorted(x for x in strikes | set(summary.breakevens) if x > 0)
    slope = slope_above_top(legs)
    out: list[Stretch] = []
    for low, high in zip([_ZERO, *edges], [*edges, None], strict=True):
        start = pnl_at(legs, low)
        if high is None:
            flat, inside = slope == 0, start + slope
        else:
            flat, inside = start == pnl_at(legs, high), pnl_at(legs, (low + high) / 2)
        if flat and best is not None and inside == best and inside > 0:
            kind = OutcomeKind.MAX_GAIN
        elif flat and worst is not None and -inside == worst and inside < 0:
            kind = OutcomeKind.MAX_LOSS
        elif inside > 0:
            kind = OutcomeKind.GAIN
        elif inside < 0:
            kind = OutcomeKind.LOSS
        else:
            kind = OutcomeKind.EVEN
        if out and out[-1].kind is kind:
            out[-1] = Stretch(kind, out[-1].low, high)
        else:
            out.append(Stretch(kind, low, high))
    return out


def worst_spans(legs: Sequence[Leg]) -> list[tuple[Decimal, Decimal | None]]:
    """Stock prices at expiry where a bounded max loss happens, as (low, high) spans, low to
    high: (0, 0) is a stock price of zero, low == high one price, high None runs on above the
    top strike. For a position whose loss above the top strike is unbounded there is no such
    place; the result is then meaningless. A two-expiry position has no single expiry to place it
    at: empty."""
    if is_two_expiry(legs):
        return []
    priced = [PricedLeg(leg, _ZERO) for leg in legs]
    kinks = sorted({_ZERO} | {leg.contract.strike for leg in legs if isinstance(leg, OptionLeg)})
    values = [pnl_at(priced, k) for k in kinks]
    worst = min(values)
    open_top = slope_above_top(priced) == 0
    hits = [i for i, v in enumerate(values) if v == worst]
    spans: list[tuple[Decimal, Decimal | None]] = []
    for _, run in groupby(enumerate(hits), key=lambda t: t[1] - t[0]):
        idx = [i for _, i in run]
        i, j = idx[0], idx[-1]
        spans.append((kinks[i], None if j == len(kinks) - 1 and open_top else kinks[j]))
    return spans


def net_premium(legs: Sequence[PricedLeg]) -> Decimal:
    """Option legs only: + credit received, - debit paid."""
    return -sum(
        (p.leg.quantity * p.leg.contract.multiplier * p.price for p in legs if isinstance(p.leg, OptionLeg)),
        _ZERO,
    )


def pnl_at(legs: Sequence[PricedLeg], price: Decimal) -> Decimal:
    """Total P&L at expiry with the stock at `price`, versus entry."""
    total = _ZERO
    for p in legs:
        leg = p.leg
        if isinstance(leg, StockLeg):
            total += leg.quantity * (price - p.price)
        else:
            k = leg.contract.strike
            intrinsic = max(_ZERO, price - k) if leg.contract.right is Right.CALL else max(_ZERO, k - price)
            total += leg.quantity * leg.contract.multiplier * (intrinsic - p.price)
    return total


def slope_above_top(legs: Sequence[PricedLeg]) -> Decimal:
    """Dollars of P&L per $1 of stock price above the top strike: 100 x net calls + shares."""
    slope = 0
    for p in legs:
        leg = p.leg
        if isinstance(leg, StockLeg):
            slope += leg.quantity
        elif leg.contract.right is Right.CALL:
            slope += leg.quantity * leg.contract.multiplier
    return Decimal(slope)


_ZERO = Decimal(0)
_CENT = Decimal("0.01")


def loses_to_zero(legs: Sequence[Leg]) -> bool:
    """Below the lowest strike the P&L slope is shares - 100 x net long puts; positive means
    the position keeps losing all the way to a stock price of zero. With two expiries, true when
    any way the front legs can settle leaves such a slope at the later expiry."""
    if is_two_expiry(legs):
        return any(_loses_to_zero_one([p.leg for p in s.legs]) for s in settlements(_unpriced(legs)))
    return _loses_to_zero_one(legs)


def unbounded_above(legs: Sequence[Leg]) -> bool:
    """Above the top strike the slope is shares + 100 x net calls; negative loses without limit.
    With two expiries, true when any way the front legs can settle leaves such a slope."""
    if is_two_expiry(legs):
        return any(_unbounded_above_one([p.leg for p in s.legs]) for s in settlements(_unpriced(legs)))
    return _unbounded_above_one(legs)


def _unpriced(legs: Sequence[Leg]) -> list[PricedLeg]:
    return [PricedLeg(leg, _ZERO) for leg in legs]


def _loses_to_zero_one(legs: Sequence[Leg]) -> bool:
    shares = sum(leg.quantity for leg in legs if isinstance(leg, StockLeg))
    long_puts = sum(
        leg.quantity * leg.contract.multiplier
        for leg in legs
        if isinstance(leg, OptionLeg) and leg.contract.right is Right.PUT
    )
    return shares - long_puts > 0


def _unbounded_above_one(legs: Sequence[Leg]) -> bool:
    shares = sum(leg.quantity for leg in legs if isinstance(leg, StockLeg))
    calls = sum(
        leg.quantity * leg.contract.multiplier
        for leg in legs
        if isinstance(leg, OptionLeg) and leg.contract.right is Right.CALL
    )
    return shares + calls < 0


def _cents(x: Decimal) -> Decimal:
    return x.quantize(_CENT, rounding=ROUND_HALF_EVEN)


def _check_supported(legs: Sequence[PricedLeg]) -> None:
    if not legs:
        raise UnsupportedStructure("no legs")
    options = [p.leg for p in legs if isinstance(p.leg, OptionLeg)]
    stocks = [p.leg for p in legs if isinstance(p.leg, StockLeg)]
    if len({o.contract.expiry for o in options}) > 2:
        raise UnsupportedStructure("legs on more than two expiries")
    if len({o.contract.underlying for o in options} | {s.symbol for s in stocks}) > 1:
        raise UnsupportedStructure("legs have different underlyings")
    if any(o.contract.adjusted for o in options):
        raise UnsupportedStructure("adjusted contract with a non-standard deliverable")
