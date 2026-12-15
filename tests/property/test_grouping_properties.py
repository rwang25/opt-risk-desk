"""Invariants of group_positions over random holdings and orders.

Held lines are drawn per account (one line per instrument, as brokers send them); orders are
drawn as subsets of those lines, sometimes with the wrong sign or too much
quantity, so every grouping step and its refusals get exercised.
"""

import random
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D

from hypothesis import given, settings
from hypothesis import strategies as st

from opt_risk_desk.grouping import SHARES_PER_CONTRACT, group_positions
from opt_risk_desk.models import (
    HeldLeg,
    Leg,
    OptionContract,
    OptionLeg,
    Order,
    OrderStatus,
    Position,
    Right,
    StockLeg,
    StrategyName,
)
from opt_risk_desk.payoff import PricedLeg, net_premium

T0 = datetime(2026, 10, 1, 15, 0, tzinfo=UTC)
EXPIRIES = [date(2026, 11, 20), date(2026, 12, 18)]
UNDERLYINGS = ["XYZ", "ABC"]


def option(underlying: str, right: Right, strike: int, expiry: date, qty: int) -> OptionLeg:
    code = "C" if right is Right.CALL else "P"
    contract = OptionContract(
        occ_symbol=f"{underlying:<6}{expiry:%y%m%d}{code}{strike * 1000:08d}",
        underlying=underlying,
        right=right,
        strike=D(strike),
        expiry=expiry,
    )
    return OptionLeg(contract=contract, quantity=qty)


def key(leg: Leg) -> str:
    return leg.contract.occ_symbol if isinstance(leg, OptionLeg) else f"stock:{leg.symbol}"


nonzero = st.integers(min_value=-3, max_value=3).filter(bool)


@st.composite
def account_lines(draw: st.DrawFn, account: str) -> list[HeldLeg]:
    lines: dict[str, HeldLeg] = {}
    for _ in range(draw(st.integers(min_value=0, max_value=6))):
        leg = option(
            draw(st.sampled_from(UNDERLYINGS)),
            draw(st.sampled_from([Right.CALL, Right.PUT])),
            draw(st.sampled_from([90, 95, 100, 105, 110])),
            draw(st.sampled_from(EXPIRIES)),
            draw(nonzero),
        )
        lines[key(leg)] = HeldLeg(account_id=account, leg=leg, avg_price=D(draw(st.integers(1, 900))) / 100)
    for symbol in draw(st.lists(st.sampled_from(UNDERLYINGS), unique=True, max_size=2)):
        qty = draw(st.sampled_from([-100, 10, 100, 150, 200, 300]))
        lines[f"stock:{symbol}"] = HeldLeg(
            account_id=account, leg=StockLeg(symbol=symbol, quantity=qty), avg_price=D(100)
        )
    return list(lines.values())


@st.composite
def subsets(draw: st.DrawFn, held: list[HeldLeg]) -> list[Leg]:
    """Some held legs, sometimes with the sign flipped or the size bumped."""
    picked = draw(st.lists(st.sampled_from(held), unique_by=lambda h: key(h.leg), max_size=4)) if held else []
    legs: list[Leg] = []
    for h in picked:
        qty = h.leg.quantity * draw(st.sampled_from([1, 1, 1, -1, 2]))
        legs.append(h.leg.model_copy(update={"quantity": qty}))
    return legs


@st.composite
def books(draw: st.DrawFn) -> tuple[list[HeldLeg], list[Order]]:
    held = draw(account_lines("A")) + draw(account_lines("B"))
    orders: list[Order] = []
    for i in range(draw(st.integers(min_value=0, max_value=4))):
        legs = draw(subsets(held))
        if not legs:
            continue
        account = draw(st.sampled_from(["A", "B"]))
        at = T0 + timedelta(days=draw(st.integers(0, 10)))
        order_id = f"o{i}"
        orders.append(
            Order(
                id=order_id,
                account_id=account,
                legs=legs,
                order_type="limit",
                time_in_force="day",
                status=draw(st.sampled_from([OrderStatus.FILLED, OrderStatus.FILLED, OrderStatus.CANCELED])),
                submitted_at=at,
            )
        )
    return held, orders


def held_quantities(held: list[HeldLeg]) -> Counter[tuple[str, str]]:
    return Counter({(h.account_id, key(h.leg)): h.leg.quantity for h in held})


def grouped_quantities(positions: list[Position]) -> Counter[tuple[str, str]]:
    total: Counter[tuple[str, str]] = Counter()
    for pos in positions:
        for leg in pos.strategy.legs:
            total[(pos.account_id, key(leg))] += leg.quantity
    return +total  # drop zero entries


@settings(max_examples=300, deadline=None)
@given(books())
def test_every_held_quantity_lands_in_exactly_one_place(
    book: tuple[list[HeldLeg], list[Order]],
) -> None:
    held, orders = book
    positions = group_positions(held, orders)
    assert grouped_quantities(positions) == +held_quantities(held)


@settings(max_examples=300, deadline=None)
@given(books())
def test_each_position_is_well_formed(book: tuple[list[HeldLeg], list[Order]]) -> None:
    held, orders = book
    prices = {(h.account_id, key(h.leg)): h.avg_price for h in held}
    positions = group_positions(held, orders)

    assert len({pos.id for pos in positions}) == len(positions)
    for pos in positions:
        strategy = pos.strategy
        options = [leg for leg in strategy.legs if isinstance(leg, OptionLeg)]
        stocks = [leg for leg in strategy.legs if isinstance(leg, StockLeg)]
        assert strategy.legs and all(leg.quantity for leg in strategy.legs)
        assert {o.contract.underlying for o in options} | {s.symbol for s in stocks} == {strategy.underlying}
        expiries = {o.contract.expiry for o in options}
        assert len(expiries) <= 2  # a calendar or diagonal, kept together by its order
        if len(expiries) == 2:
            assert strategy.later_expiry == max(expiries) and strategy.expiry == min(expiries)
            # A calendar or diagonal has a name; any other two-expiry order stays one position too.
            assert strategy.name in (StrategyName.CALENDAR, StrategyName.DIAGONAL, StrategyName.CUSTOM)
        assert len({key(leg) for leg in strategy.legs}) == len(strategy.legs)  # no instrument twice
        long_shares = sum(s.quantity for s in stocks if s.quantity > 0)
        assert 0 <= strategy.covered_shares <= long_shares
        assert strategy.covered_shares % SHARES_PER_CONTRACT == 0 or not options
        expected = net_premium([PricedLeg(o, prices[(pos.account_id, key(o))]) for o in options])
        assert pos.entry_net_premium == expected


@settings(max_examples=200, deadline=None)
@given(books(), st.randoms(use_true_random=False))
def test_grouping_is_deterministic_and_ignores_line_order(
    book: tuple[list[HeldLeg], list[Order]], rnd: random.Random
) -> None:
    held, orders = book
    first = group_positions(held, orders)
    assert group_positions(held, orders) == first
    shuffled = list(held)
    rnd.shuffle(shuffled)
    assert sorted(group_positions(shuffled, orders), key=lambda p: p.id) == sorted(first, key=lambda p: p.id)


def test_a_two_expiry_order_that_is_no_calendar_stays_one_custom_position() -> None:
    near, far = option("XYZ", Right.CALL, 90, EXPIRIES[0], 1), option("XYZ", Right.CALL, 90, EXPIRIES[1], 1)
    held = [HeldLeg(account_id="A", leg=leg, avg_price=D("1.00")) for leg in (near, far)]
    order = Order(
        id="o0",
        account_id="A",
        legs=[near, far],
        order_type="limit",
        time_in_force="day",
        status=OrderStatus.FILLED,
        submitted_at=T0,
    )
    [position] = group_positions(held, [order])
    assert position.strategy.name is StrategyName.CUSTOM
    assert (position.strategy.expiry, position.strategy.later_expiry) == (EXPIRIES[0], EXPIRIES[1])
