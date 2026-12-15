"""worst_spans(): where at expiry a bounded max loss happens.

Hand-worked cases first, then brute force: on a fine price grid (0, every strike, every 5
cents) the prices whose P&L equals the minimum must be exactly the prices inside the spans.
"""

from decimal import Decimal as D

from hypothesis import given, settings

from opt_risk_desk.payoff import PricedLeg, pnl_at, slope_above_top, worst_spans

from .cases import CASES, call, put, shares
from .test_payoff_bruteforce import STRIKES, grid, positions


def spans(priced: list[PricedLeg]) -> list[tuple[D, D | None]]:
    return worst_spans([p.leg for p in priced])


def test_put_spread_loses_most_below_its_lower_strike() -> None:
    assert spans([put("95", -1, "2.50"), put("90", 1, "1.00")]) == [(D(0), D(90))]


def test_naked_put_loses_most_at_zero() -> None:
    assert spans([put("90", -1, "2.00")]) == [(D(0), D(0))]


def test_covered_call_loses_most_at_zero() -> None:
    assert spans([shares(100), call("105", -1, "2.00")]) == [(D(0), D(0))]


def test_call_spread_bought_loses_most_below_its_lower_strike() -> None:
    assert spans([call("95", 1, "3.00"), call("100", -1, "1.00")]) == [(D(0), D(95))]


def test_iron_condor_loses_most_on_both_sides() -> None:
    legs = [put("90", 1, "0.50"), put("95", -1, "1.50"), call("105", -1, "1.50"), call("110", 1, "0.50")]
    assert spans(legs) == [(D(0), D(90)), (D(110), None)]


def test_short_butterfly_loses_most_at_one_price() -> None:
    assert spans([call("95", -1, "6.00"), call("100", 2, "3.00"), call("105", -1, "1.00")]) == [
        (D(100), D(100))
    ]


def test_long_call_loses_most_anywhere_below_its_strike() -> None:
    assert spans([call("100", 1, "3.00")]) == [(D(0), D(100))]


def test_a_box_loses_the_same_wherever_the_stock_ends() -> None:
    legs = [call("95", 1, "6"), call("100", -1, "3"), put("100", 1, "3"), put("95", -1, "1")]
    assert spans(legs) == [(D(0), None)]


def check(priced: list[PricedLeg]) -> None:
    if slope_above_top(priced) < 0:
        return  # unbounded above: no place where the worst happens
    found = worst_spans([p.leg for p in priced])
    prices = sorted(set(grid(max(STRIKES))))
    pnl = {x: pnl_at(priced, x) for x in prices}
    worst = min(pnl.values())
    for x, v in pnl.items():
        inside = any(lo <= x and (hi is None or x <= hi) for lo, hi in found)
        assert (v == worst) == inside, (x, v, worst, found)


def test_golden_cases_agree_with_brute_force() -> None:
    for case in CASES:
        check(case.legs)


@settings(max_examples=300, deadline=None)
@given(positions())
def test_random_positions_agree_with_brute_force(priced: list[PricedLeg]) -> None:
    check(priced)
