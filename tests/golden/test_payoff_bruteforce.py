"""analyze() against brute force over a fine price grid, for random single-expiry positions.

The grid holds 0, every strike and every 5 cents up to well past the top strike, so it
contains every kink: its minimum and maximum are exact for bounded cases, and every
sign change of the P&L must sit next to a reported breakeven.
"""

from decimal import Decimal as D

from hypothesis import given, settings
from hypothesis import strategies as st

from opt_risk_desk.models import Bounded, OptionLeg, Unbounded
from opt_risk_desk.payoff import PricedLeg, analyze, pnl_at

from .cases import CASES, call, put, shares

CENT = D("0.01")
STRIKES = [D(k) for k in range(80, 125, 5)]


@st.composite
def positions(draw: st.DrawFn) -> list[PricedLeg]:
    n = draw(st.integers(min_value=1, max_value=4))
    legs: list[PricedLeg] = []
    for _ in range(n):
        make = draw(st.sampled_from([call, put]))
        strike = draw(st.sampled_from(STRIKES))
        qty = draw(st.integers(min_value=-3, max_value=3).filter(bool))
        cents = draw(st.integers(min_value=5, max_value=1500))
        legs.append(make(str(strike), qty, str(D(cents) / 100)))
    if draw(st.booleans()):
        legs.append(shares(draw(st.sampled_from([-100, 100, 200, 50]))))
    return legs


def grid(top: D, strikes: list[D] = STRIKES) -> list[D]:
    end = int((top + 30) * 100)
    return [D(i) * CENT for i in range(0, end + 1, 5)] + strikes


def check(legs: list[PricedLeg]) -> None:
    result = analyze(legs)
    strikes = STRIKES + [p.leg.contract.strike for p in legs if isinstance(p.leg, OptionLeg)]
    top = max(strikes)
    prices = sorted(set(grid(top, strikes)))
    pnl = [pnl_at(legs, x) for x in prices]
    far = pnl_at(legs, top + 1000) - pnl_at(legs, top + 999)  # slope far above every strike

    if far < 0:
        assert isinstance(result.max_loss, Unbounded)
        assert result.max_loss.per_dollar == -far
        assert result.max_loss.from_price == max(
            p.leg.contract.strike for p in legs if isinstance(p.leg, OptionLeg)
        )
    else:
        assert result.max_loss == Bounded(amount=max(D(0), -min(pnl)))
    if far > 0:
        assert isinstance(result.max_gain, Unbounded)
        assert result.max_gain.per_dollar == far
    else:
        assert result.max_gain == Bounded(amount=max(D(0), max(pnl)))

    for a, b, fa, fb in zip(prices, prices[1:], pnl, pnl[1:], strict=False):
        if fa * fb < 0:
            assert any(a - CENT <= be <= b + CENT for be in result.breakevens), (a, b, result.breakevens)
    steepest = sum(abs(p.leg.quantity) * (100 if isinstance(p.leg, OptionLeg) else 1) for p in legs)
    for be in result.breakevens:
        # Rounding a breakeven to the cent moves P&L by at most half a cent of the steepest slope.
        assert abs(pnl_at(legs, be)) <= steepest * CENT / 2


def test_golden_cases_agree_with_brute_force() -> None:
    for case in CASES:
        check(case.legs)


@settings(max_examples=150, deadline=None)
@given(positions())
def test_random_positions_agree_with_brute_force(legs: list[PricedLeg]) -> None:
    check(legs)
