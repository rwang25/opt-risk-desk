"""stretches(): stock prices at expiry split where the position ends the same way.

Hand-worked cases first, then brute force: on a fine price grid every price inside a stretch
must have the P&L its kind says (at the cap, a profit, zero, a loss, or the most it can lose),
the stretches must tile [0, inf) in order, and neighbours must differ. A gain or loss stretch
may touch its extreme at one kink (a butterfly's peak), but never sits there throughout.
"""

from decimal import Decimal as D
from itertools import pairwise

from hypothesis import given, settings

from opt_risk_desk.models import OutcomeKind
from opt_risk_desk.payoff import PricedLeg, Stretch, analyze, pnl_at, stretches

from .cases import CASES, call, put, shares
from .test_payoff_bruteforce import CENT, STRIKES, grid, positions

GAIN, MAX_GAIN, EVEN, LOSS, MAX_LOSS = (
    OutcomeKind.GAIN, OutcomeKind.MAX_GAIN, OutcomeKind.EVEN, OutcomeKind.LOSS, OutcomeKind.MAX_LOSS,
)  # fmt: skip


def s(kind: OutcomeKind, low: str, high: str | None) -> Stretch:
    return Stretch(kind=kind, low=D(low), high=None if high is None else D(high))


def test_credit_put_spread() -> None:
    legs = [put("95", -1, "2.50"), put("90", 1, "1.00")]  # 1.50 credit, breakeven 93.50
    assert stretches(legs) == [
        s(MAX_LOSS, "0", "90"),
        s(LOSS, "90", "93.50"),
        s(GAIN, "93.50", "95"),
        s(MAX_GAIN, "95", None),
    ]


def test_iron_condor_has_a_loss_on_each_side() -> None:
    legs = [put("90", 1, "0.50"), put("95", -1, "1.50"), call("105", -1, "1.50"), call("110", 1, "0.50")]
    assert stretches(legs) == [
        s(MAX_LOSS, "0", "90"),
        s(LOSS, "90", "93"),
        s(GAIN, "93", "95"),
        s(MAX_GAIN, "95", "105"),
        s(GAIN, "105", "107"),
        s(LOSS, "107", "110"),
        s(MAX_LOSS, "110", None),
    ]


def test_long_call_gains_without_a_cap() -> None:
    assert stretches([call("100", 1, "3.00")]) == [
        s(MAX_LOSS, "0", "100"),
        s(LOSS, "100", "103"),
        s(GAIN, "103", None),
    ]


def test_naked_short_call_loses_without_a_limit() -> None:
    assert stretches([call("110", -1, "2.00")]) == [
        s(MAX_GAIN, "0", "110"),
        s(GAIN, "110", "112"),
        s(LOSS, "112", None),
    ]


def test_naked_put_reaches_its_most_only_at_zero() -> None:
    # The most it can lose ($8,800) is at a stock price of exactly 0, so no stretch sits there.
    assert stretches([put("90", -1, "2.00")]) == [
        s(LOSS, "0", "88"),
        s(GAIN, "88", "90"),
        s(MAX_GAIN, "90", None),
    ]


def test_long_butterfly_peaks_at_one_price() -> None:
    legs = [call("95", 1, "6.00"), call("100", -2, "3.00"), call("105", 1, "1.00")]  # 1.00 debit
    assert stretches(legs) == [
        s(MAX_LOSS, "0", "95"),
        s(LOSS, "95", "96"),
        s(GAIN, "96", "104"),  # the strike at 100 sits inside one gain: neighbours merge
        s(LOSS, "104", "105"),
        s(MAX_LOSS, "105", None),
    ]


def test_covered_call() -> None:
    assert stretches([shares(100), call("105", -1, "2.00")]) == [
        s(LOSS, "0", "98"),
        s(GAIN, "98", "105"),
        s(MAX_GAIN, "105", None),
    ]


def test_a_flat_stretch_at_zero_is_even() -> None:
    # Bought the 95/100 call spread for its full width: it can only lose or come out even.
    assert stretches([call("95", 1, "5.00"), call("100", -1, "0")]) == [
        s(MAX_LOSS, "0", "95"),
        s(LOSS, "95", "100"),
        s(EVEN, "100", None),
    ]


def check(legs: list[PricedLeg]) -> None:
    summary = analyze(legs)
    parts = stretches(legs)
    assert parts[0].low == 0 and parts[-1].high is None
    for a, b in pairwise(parts):
        assert a.high == b.low and a.kind != b.kind
    best = summary.max_gain.amount if summary.max_gain.kind == "bounded" else None
    worst = summary.max_loss.amount if summary.max_loss.kind == "bounded" else None
    top = max(STRIKES)
    seen: dict[int, list[D]] = {}
    for x in sorted(set(grid(top))):
        if any(abs(x - be) <= CENT for be in summary.breakevens):
            continue  # breakevens are rounded to the cent, so their neighbours may flip sign
        inside = [p for p in parts if p.low < x and (p.high is None or x < p.high)]
        if not inside:
            continue  # x is an edge
        kind, pnl = inside[0].kind, pnl_at(legs, x)
        seen.setdefault(parts.index(inside[0]), []).append(pnl)
        if kind is MAX_GAIN:
            assert pnl == best and pnl > 0, (x, pnl, kind)
        elif kind is GAIN:
            assert pnl > 0 and (best is None or pnl <= best), (x, pnl, kind)
        elif kind is EVEN:
            assert pnl == 0, (x, pnl, kind)
        elif kind is LOSS:
            assert pnl < 0 and (worst is None or -pnl <= worst), (x, pnl, kind)
        else:
            assert -pnl == worst and pnl < 0, (x, pnl, kind)
    for i, values in seen.items():
        if parts[i].kind is GAIN and best is not None:
            assert min(values) < best, parts[i]
        if parts[i].kind is LOSS and worst is not None:
            assert -max(values) < worst, parts[i]


def test_golden_cases_agree_with_brute_force() -> None:
    for case in CASES:
        check(case.legs)


@settings(max_examples=150, deadline=None)
@given(positions())
def test_random_positions_agree_with_brute_force(legs: list[PricedLeg]) -> None:
    check(legs)
