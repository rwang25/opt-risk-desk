"""Added risk against held shares, checked by brute force over a fine price grid at expiry.

Market orders on the synthetic chain, so entries are the quoted mids and the claimed shares
are valued at the fresh stock mid (100.00): every number here is independent of the engine.
"""

from collections.abc import Sequence
from decimal import Decimal as D

import pytest

from opt_risk_desk.incremental import claimed_shares, trade_added_risk, uncovered_rest
from opt_risk_desk.market import quote_for
from opt_risk_desk.models import (
    Amount,
    Bounded,
    Leg,
    Right,
    ScenarioInputs,
    StockLeg,
    TradeSpec,
)
from opt_risk_desk.payoff import PricedLeg, pnl_at
from tests.synthetic import NOW, leg, snapshot

P, C = Right.PUT, Right.CALL
SNAP = snapshot()
SPOT = D("100.00")


def _entry(lg: Leg) -> D:
    if isinstance(lg, StockLeg):
        return SPOT
    mid = quote_for(SNAP, lg.contract).quote.mid
    assert mid is not None
    return mid


def _brute_worst(legs: Sequence[Leg]) -> D:
    priced = [PricedLeg(lg, _entry(lg)) for lg in legs]
    grid = [D(i) / 100 for i in range(0, 40001)]  # $0.00 to $400.00 by the cent
    return max(D(0), -min(pnl_at(priced, s) for s in grid))


def _added(trade_legs: list[Leg], free: int) -> tuple[int, Amount]:
    spec = TradeSpec.model_validate({"account_id": "A1", "legs": trade_legs, "order_type": "market"})
    inputs = ScenarioInputs(trade=spec, market=[SNAP], events=[], now=NOW)
    claimed = claimed_shares(trade_legs, free)
    return claimed, trade_added_risk(inputs, claimed, SNAP)[1].max_loss


def _expected(trade_legs: list[Leg], claimed: int) -> D:
    """The worsening of the claimed shares' worst case, or the uncovered rest's own worst case
    when the trade has more than the covered calls, whichever is larger."""
    shares: list[Leg] = [StockLeg(symbol="XYZ", quantity=claimed)] if claimed else []
    both = _brute_worst([*trade_legs, *shares])
    alone = _brute_worst(shares) if shares else D(0)
    rest = uncovered_rest(trade_legs, claimed) if claimed else []
    return max(D(0), both - alone, _brute_worst(rest) if rest else D(0))


CASES: dict[str, tuple[list[Leg], int, int]] = {
    # name: (trade legs, free shares held, shares the trade should claim)
    "covered call on held shares": ([leg(C, 110, -1)], 100, 100),
    "collar on held shares": ([leg(P, 90, 1), leg(C, 110, -1)], 150, 100),
    "short strangle, call covered": ([leg(P, 90, -1), leg(C, 110, -1)], 100, 100),
    "buy-write brings its own shares": ([StockLeg(symbol="XYZ", quantity=100), leg(C, 110, -1)], 300, 0),
    "call vertical claims nothing": ([leg(C, 105, -1), leg(C, 110, 1)], 200, 0),
    # One call covered; the 100/110 call spread left over is charged on its own.
    "two short calls, one covered, one spread": ([leg(C, 100, -2), leg(C, 110, 1)], 100, 100),
    # Covered calls are the highest strikes, so the rest keeps the wider 100/115 spread.
    "covered call takes the highest strike": ([leg(C, 100, -1), leg(C, 105, -1), leg(C, 115, 1)], 100, 100),
}


@pytest.mark.parametrize("name", list(CASES))
def test_added_max_loss_matches_brute_force(name: str) -> None:
    trade_legs, free, want_claim = CASES[name]
    claimed, max_loss = _added(trade_legs, free)
    assert claimed == want_claim
    expected = _expected(trade_legs, claimed)
    assert max_loss == Bounded(amount=expected)


def test_covered_call_on_held_shares_adds_nothing() -> None:
    _, max_loss = _added([leg(C, 110, -1)], 100)
    assert max_loss == Bounded(amount=D(0))


def test_short_call_with_too_few_free_shares_is_naked() -> None:
    claimed, max_loss = _added([leg(C, 110, -1)], 99)
    assert claimed == 0
    assert max_loss.kind == "unbounded"


def test_uncovered_call_spread_beside_a_covered_call_is_not_free() -> None:
    _, max_loss = _added([leg(C, 100, -2), leg(C, 110, 1)], 100)
    _, spread_alone = _added([leg(C, 100, -1), leg(C, 110, 1)], 0)
    assert max_loss == spread_alone and max_loss.kind == "bounded" and max_loss.amount > 0
