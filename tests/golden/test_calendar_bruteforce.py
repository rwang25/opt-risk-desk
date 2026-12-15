"""Two-expiry payoffs (payoff.py) against brute force over front and later prices.

Independently of `settlements`, each front price on a fine grid (0, every front strike and
every 5 cents) settles the front legs: an in-the-money call delivers its shares at the strike,
a put takes them away; those shares and the later legs are then valued at each later price on
the same kind of grid. The worst and best P&L over the whole grid must equal `analyze`'s max loss
and max gain when bounded; when unbounded, some settlement must keep falling (or rising) far
above every strike at the reported rate. A property test then checks that the model-free max
loss of a position whose later legs are all long holds whatever the later legs are worth when
the front expires: priced on the tree at any volatility, closing everything at the front expiry
never loses more.
"""

from datetime import datetime, time
from decimal import Decimal as D
from itertools import combinations

from hypothesis import given, settings
from hypothesis import strategies as st

from opt_risk_desk.models import Bounded, OptionLeg, Right, StockLeg, Unbounded
from opt_risk_desk.payoff import PricedLeg, analyze
from opt_risk_desk.pricing import american_price

from .cases import CALENDAR_CASES, EXP, LATER, call, put, shares

CENT = D("0.01")
STRIKES = [D(k) for k in range(85, 120, 5)]


def _intrinsic(right: Right, strike: D, price: D) -> D:
    return max(D(0), price - strike) if right is Right.CALL else max(D(0), strike - price)


def held_pnl(
    legs: list[PricedLeg],
    front_price: D,
    later_price: D,
    at_strike: frozenset[int] = frozenset(),
    dividend: D = D(0),
) -> D:
    """P&L at the later expiry with the stock at `front_price` when the front legs expire; the
    legs whose positions are in `at_strike` sit exactly at their strike and are exercised; net short
    shares between the expiries owe `dividend`; net long ones get nothing (as on one expiry)."""
    total = D(0)
    held = 0
    for i, p in enumerate(legs):
        leg = p.leg
        if isinstance(leg, StockLeg):
            total += leg.quantity * (later_price - p.price)
            held += leg.quantity
            continue
        c = leg.contract
        size = leg.quantity * c.multiplier
        total -= size * p.price
        if c.expiry == LATER:
            total += size * _intrinsic(c.right, c.strike, later_price)
        elif c.right is Right.CALL and (
            front_price > c.strike or (i in at_strike and c.strike == front_price)
        ):
            total += size * (later_price - c.strike)  # bought (or delivered) at the strike
            held += size
        elif c.right is Right.PUT and (
            front_price < c.strike or (i in at_strike and c.strike == front_price)
        ):
            total += size * (c.strike - later_price)  # sold (or taken) at the strike
            held -= size
    return total + min(0, held) * dividend


def _grid(strikes: list[D], step: int = 25) -> list[D]:
    top = int((max(strikes) + 30) * 100)
    return sorted({*(D(i) * CENT for i in range(0, top + 1, step)), *strikes})


def check(legs: list[PricedLeg], dividend: D = D(0)) -> None:
    result = analyze(legs, dividend)
    strikes = [p.leg.contract.strike for p in legs if isinstance(p.leg, OptionLeg)]
    front = sorted(
        {p.leg.contract.strike for p in legs if isinstance(p.leg, OptionLeg) and p.leg.contract.expiry == EXP}
    )
    front_prices = sorted({*_grid(strikes), *(k - CENT for k in front), *(k + CENT for k in front)})
    later_prices = _grid(strikes)
    cases: list[tuple[D, frozenset[int]]] = [(f, frozenset()) for f in front_prices]
    for k in front:  # exactly at a front strike, any of the legs there may be exercised
        at = [
            i
            for i, p in enumerate(legs)
            if isinstance(p.leg, OptionLeg) and p.leg.contract.expiry == EXP and p.leg.contract.strike == k
        ]
        cases += [(k, frozenset(c)) for n in range(1, len(at) + 1) for c in combinations(at, n)]
    values = [held_pnl(legs, f, x, chosen, dividend) for f, chosen in cases for x in later_prices]
    far = max(strikes) + 1000
    slopes = [
        held_pnl(legs, f, far + 1, chosen, dividend) - held_pnl(legs, f, far, chosen, dividend)
        for f, chosen in cases
    ]
    if min(slopes) < 0:
        assert isinstance(result.max_loss, Unbounded)
        assert result.max_loss.per_dollar == -min(slopes)
    else:
        assert result.max_loss == Bounded(amount=max(D(0), -min(values)))
    if max(slopes) > 0:
        assert isinstance(result.max_gain, Unbounded)
        assert result.max_gain.per_dollar == max(slopes)
    else:
        assert result.max_gain == Bounded(amount=max(D(0), max(values)))
    assert result.breakevens == []


def test_calendar_golden_cases_agree_with_brute_force() -> None:
    for case in CALENDAR_CASES:
        check(case.legs)
        check(case.legs, D("1.03"))


def test_a_dividend_between_the_expiries_is_owed_on_assigned_short_shares() -> None:
    """The long call calendar's front call, assigned, leaves 100 shares short through a $1.03
    ex-date before the later expiry: $103 more than the $120 debit."""
    legs = [call("100", -1, "3.00"), call("100", 1, "4.20", LATER)]
    assert analyze(legs, D("1.03")).max_loss == Bounded(amount=D("223"))
    # A long put calendar's assigned shares are long: they receive it, so the debit stays the worst.
    assert analyze([put("100", -1, "2.80"), put("100", 1, "3.90", LATER)], D("1.03")).max_loss == Bounded(
        amount=D("110")
    )


@st.composite
def calendars(draw: st.DrawFn) -> list[PricedLeg]:
    n = draw(st.integers(min_value=2, max_value=4))
    legs: list[PricedLeg] = []
    for i in range(n):
        make = draw(st.sampled_from([call, put]))
        strike = draw(st.sampled_from(STRIKES))
        qty = draw(st.integers(min_value=-2, max_value=2).filter(bool))
        cents = draw(st.integers(min_value=5, max_value=1500))
        expiry = EXP if i == 0 else LATER if i == 1 else draw(st.sampled_from([EXP, LATER]))
        legs.append(make(str(strike), qty, str(D(cents) / 100), expiry))
    if draw(st.booleans()):
        legs.append(shares(draw(st.sampled_from([-100, 100, 200]))))
    return legs


@settings(max_examples=60, deadline=None)
@given(calendars(), st.sampled_from([D(0), D("0.50"), D("1.03")]))
def test_random_calendars_agree_with_brute_force(legs: list[PricedLeg], dividend: D) -> None:
    check(legs, dividend)


@st.composite
def long_later(draw: st.DrawFn) -> tuple[list[PricedLeg], float, float]:
    legs = draw(calendars())
    legs = [
        p
        for p in legs
        if not (isinstance(p.leg, OptionLeg) and p.leg.contract.expiry == LATER and p.leg.quantity < 0)
    ]
    if not any(isinstance(p.leg, OptionLeg) and p.leg.contract.expiry == LATER for p in legs):
        legs.append(call("100", 1, "4.00", LATER))
    if not any(isinstance(p.leg, OptionLeg) and p.leg.contract.expiry == EXP for p in legs):
        legs.append(call("100", -1, "3.00"))
    spot = draw(st.floats(min_value=1, max_value=250))
    vol = draw(st.floats(min_value=0.05, max_value=2.0))
    return legs, spot, vol


@settings(max_examples=60, deadline=None)
@given(long_later())
def test_max_loss_holds_whatever_the_later_legs_are_worth(case: tuple[list[PricedLeg], float, float]) -> None:
    """Closing everything at the front expiry: front legs at intrinsic, later legs at a tree price
    (at least intrinsic, as American options are), never loses more than the max loss."""
    legs, spot, vol = case
    result = analyze(legs)
    if not isinstance(result.max_loss, Bounded):
        return
    years = ((datetime.combine(LATER, time(16)) - datetime.combine(EXP, time(16))).days) / 365
    s = D(str(round(spot, 2)))
    total = D(0)
    for p in legs:
        leg = p.leg
        if isinstance(leg, StockLeg):
            total += leg.quantity * (s - p.price)
            continue
        c = leg.contract
        if c.expiry == EXP:
            value = _intrinsic(c.right, c.strike, s)
        else:
            model = float(
                american_price(float(s), float(c.strike), years, 0.04, vol, c.right.value).ravel()[0]
            )
            value = D(str(round(model, 6)))
        total += leg.quantity * c.multiplier * (value - p.price)
    assert total >= -result.max_loss.amount - CENT


def test_a_dividend_is_owed_on_net_short_shares_and_never_credited() -> None:
    """Covered by its own shares, an assigned call owes nothing; a put assigned into long shares
    gets nothing counted for the dividend it would receive (as on one expiry)."""
    covered = [shares(100, "100"), call("100", -1, "2.00"), call("100", 1, "3.20", LATER)]
    assert analyze(covered, D("1.03")).max_loss == analyze(covered).max_loss
    check(covered, D("1.03"))
    put_calendar = [put("100", -1, "2.00"), put("100", 1, "3.10", LATER)]
    assert analyze(put_calendar, D("1.03")).max_loss == analyze(put_calendar).max_loss
