"""Group broker position lines into strategies.

In order:
1. Legs filled in one multi-leg broker order form one strategy.
2. Otherwise group by underlying and expiry, and pair shares with the short calls or
   long puts they cover (100 shares per contract). Uncovered calls are naked.
3. When the grouping is ambiguous, mark Position.grouping = "ambiguous".

How each step reads the inputs:
- Held quantities form a pool per account. A filled multi-leg Order (step 1) claims its legs
  only if every leg is still in the pool with the same sign and at least its quantity, so
  closing orders claim nothing. Newest order first; mixed underlyings or more than two expiries
  are left to step 2 (two expiries is a calendar or diagonal, kept together as filled). Claimed
  legs take free whole lots of shares they need, as in step 2.
- Step 2 pairs whole lots of 100 long shares with an expiry group's net short calls and net
  long puts (a put spread needs no shares). If several expiries want more shares than are
  held, shares go to the nearest expiry first and those groups are marked ambiguous.
  Shares left over form a STOCK position; short stock is never paired.
- A step-2 group with several option legs that matches no named strategy is ambiguous.
- Entry premium uses the broker's average price per share (times the contract multiplier) for
  every grouping step; share cost is not included.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from opt_risk_desk.models import (
    HeldLeg,
    Leg,
    OptionLeg,
    Order,
    OrderStatus,
    Position,
    Right,
    StockLeg,
    Strategy,
    StrategyName,
)
from opt_risk_desk.payoff import PricedLeg, net_premium

SHARES_PER_CONTRACT = 100

Grouping = Literal["auto", "ambiguous"]


def group_positions(held: Sequence[HeldLeg], orders: Sequence[Order] = ()) -> list[Position]:
    positions: list[Position] = []
    for account_id in sorted({h.account_id for h in held}):
        pool = _Pool([h for h in held if h.account_id == account_id])
        fills = sorted(
            (
                o
                for o in orders
                if o.account_id == account_id and o.status == OrderStatus.FILLED and len(o.legs) > 1
            ),
            key=lambda o: o.submitted_at,
            reverse=True,
        )
        for order in fills:
            if pool.claim(order.legs):
                legs = pool.cover(order.legs)
                positions.append(
                    pool.position(f"{account_id}:order:{order.id}", legs, "auto", order.submitted_at)
                )
        positions.extend(_group_rest(account_id, pool))
    return positions


@dataclass(frozen=True)
class Combination:
    """Open positions on one account and underlying (one expiry, or two for a calendar or
    diagonal) whose legs together make a named strategy: a fact about the legs."""

    position_ids: tuple[str, ...]
    name: StrategyName
    legs: tuple[Leg, ...]


COMBINES_INTO = (
    StrategyName.IRON_CONDOR,
    StrategyName.IRON_BUTTERFLY,
    StrategyName.STRADDLE,
    StrategyName.STRANGLE,
)


# Named strategies two one-expiry positions on different expiries make together.
ACROSS_EXPIRIES = (StrategyName.CALENDAR, StrategyName.DIAGONAL)


def combinations(positions: Sequence[Position]) -> list[Combination]:
    """Pairs of open option-only positions that are one named strategy together (two verticals
    that make an iron condor, a call and a put that make a strangle, a short call and a later
    long one that make a calendar). A position is in at most one pair: the first found, in
    position order."""
    options_only = [
        p
        for p in positions
        if p.status == "open"
        and p.strategy.expiry is not None
        and all(isinstance(leg, OptionLeg) for leg in p.strategy.legs)
    ]
    used: set[str] = set()
    out: list[Combination] = []
    for i, a in enumerate(options_only):
        for b in options_only[i + 1 :]:
            if a.id in used or b.id in used:
                continue
            if (a.account_id, a.strategy.underlying) != (b.account_id, b.strategy.underlying):
                continue
            same = a.strategy.expiry == b.strategy.expiry
            if not same and (a.strategy.later_expiry is not None or b.strategy.later_expiry is not None):
                continue  # one expiry each, two between them at most
            legs = merge_legs([*a.strategy.legs, *b.strategy.legs])
            name = classify(legs)
            if name in (COMBINES_INTO if same else ACROSS_EXPIRIES):
                used |= {a.id, b.id}
                out.append(Combination((a.id, b.id), name, tuple(legs)))
    return out


def merge_legs(legs: Sequence[Leg]) -> list[Leg]:
    """One leg per instrument, quantities added, zero lines dropped, in first-seen order."""
    total: dict[str, Leg] = {}
    for leg in legs:
        key = _key(leg)
        if key in total:
            total[key] = total[key].model_copy(update={"quantity": total[key].quantity + leg.quantity})
        else:
            total[key] = leg
    return [leg for leg in total.values() if leg.quantity]


def strategy_for(legs: Sequence[Leg], premium: Decimal) -> Strategy:
    """Name and describe one position's legs; `premium` is the option legs' net (+ credit)."""
    options = [leg for leg in legs if isinstance(leg, OptionLeg)]
    long_shares = sum(leg.quantity for leg in legs if isinstance(leg, StockLeg) and leg.quantity > 0)
    expiries = {o.contract.expiry for o in options}
    return Strategy(
        name=classify(legs),
        direction=None if not options or premium == 0 else ("credit" if premium > 0 else "debit"),
        underlying=underlying_of(legs[0]),
        expiry=min(o.contract.expiry for o in options) if options else None,
        legs=list(legs),
        covered_shares=min(long_shares // SHARES_PER_CONTRACT * SHARES_PER_CONTRACT, shares_needed(legs)),
        later_expiry=max(expiries) if len(expiries) > 1 else None,
    )


def classify(legs: Sequence[Leg]) -> StrategyName:
    """Name a single-underlying set of legs; CUSTOM when nothing fits. On two expiries only a
    calendar or diagonal (one right, one leg each side, same size) has a name."""
    options = sorted((leg for leg in legs if isinstance(leg, OptionLeg)), key=lambda o: o.contract.strike)
    if len({o.contract.expiry for o in options}) > 1:
        return _classify_two_expiries(options, any(isinstance(leg, StockLeg) for leg in legs))
    shares = sum(leg.quantity for leg in legs if isinstance(leg, StockLeg))
    calls = [o for o in options if o.contract.right is Right.CALL]
    puts = [o for o in options if o.contract.right is Right.PUT]
    if not options:
        return StrategyName.STOCK if shares else StrategyName.CUSTOM
    if shares:
        return _classify_with_stock(shares, calls, puts)
    if len(options) == 1:
        [o] = options
        long = o.quantity > 0
        if o.contract.right is Right.CALL:
            return StrategyName.LONG_CALL if long else StrategyName.SHORT_CALL
        return StrategyName.LONG_PUT if long else StrategyName.SHORT_PUT
    sizes = {abs(o.quantity) for o in options}
    if len(sizes) != 1:
        return StrategyName.CUSTOM
    if len(options) == 2:
        a, b = options
        same_sign = (a.quantity > 0) == (b.quantity > 0)
        if a.contract.right is b.contract.right and not same_sign and a.contract.strike != b.contract.strike:
            return StrategyName.CALL_VERTICAL if a.contract.right is Right.CALL else StrategyName.PUT_VERTICAL
        if len(calls) == 1 and len(puts) == 1 and same_sign:
            if calls[0].contract.strike == puts[0].contract.strike:
                return StrategyName.STRADDLE
            if puts[0].contract.strike < calls[0].contract.strike:
                return StrategyName.STRANGLE
        return StrategyName.CUSTOM
    if len(options) == 4 and len(calls) == 2 and len(puts) == 2:
        long_put, short_put = puts
        short_call, long_call = calls
        if (
            long_put.quantity > 0 > short_put.quantity
            and short_call.quantity < 0 < long_call.quantity
            and long_put.contract.strike < short_put.contract.strike
            and short_call.contract.strike < long_call.contract.strike
        ):
            if short_put.contract.strike == short_call.contract.strike:
                return StrategyName.IRON_BUTTERFLY
            if short_put.contract.strike < short_call.contract.strike:
                return StrategyName.IRON_CONDOR
    return StrategyName.CUSTOM


def _classify_two_expiries(options: Sequence[OptionLeg], shares: bool) -> StrategyName:
    if shares or len(options) != 2:
        return StrategyName.CUSTOM
    a, b = options
    if a.contract.right is not b.contract.right or a.quantity != -b.quantity:
        return StrategyName.CUSTOM
    return StrategyName.CALENDAR if a.contract.strike == b.contract.strike else StrategyName.DIAGONAL


_KIND_WORDS = {
    StrategyName.LONG_CALL: "long call",
    StrategyName.LONG_PUT: "long put",
    StrategyName.SHORT_CALL: "short call",
    StrategyName.SHORT_PUT: "short put",
    StrategyName.IRON_CONDOR: "iron condor",
    StrategyName.IRON_BUTTERFLY: "iron butterfly",
    StrategyName.COVERED_CALL: "covered call",
    StrategyName.PROTECTIVE_PUT: "protective put",
    StrategyName.COLLAR: "collar",
    StrategyName.STOCK: "shares",
    StrategyName.CUSTOM: "position",
}


def vertical_side(legs: Sequence[Leg]) -> Literal["credit", "debit"] | None:
    """A vertical's side by its strikes alone, so a spread opened at an odd price still reads
    right: buying the call nearer the money (the lower strike) or the put nearer the money (the
    higher strike) costs money; the other way pays. None for anything but a vertical. Names only:
    `Strategy.direction` stays what the entry premium says, so a vertical filled at a price on
    the wrong side of zero can be named a credit spread with a debit direction."""
    options = [leg for leg in legs if isinstance(leg, OptionLeg)]
    name = classify(legs)
    if name not in (StrategyName.CALL_VERTICAL, StrategyName.PUT_VERTICAL):
        return None
    long = next(o for o in options if o.quantity > 0).contract.strike
    short = next(o for o in options if o.quantity < 0).contract.strike
    return "debit" if (long < short) == (name is StrategyName.CALL_VERTICAL) else "credit"


def kind_words(legs: Sequence[Leg]) -> str:
    """What a set of legs is, in plain words: "put credit spread", "call debit spread",
    "short strangle", "iron condor" (always the credit kind: `classify` names no other)."""
    name = classify(legs)
    if name in (StrategyName.CALL_VERTICAL, StrategyName.PUT_VERTICAL):
        right = "call" if name is StrategyName.CALL_VERTICAL else "put"
        return f"{right} {vertical_side(legs)} spread"
    if name in (StrategyName.STRADDLE, StrategyName.STRANGLE):
        long = next(leg for leg in legs if isinstance(leg, OptionLeg)).quantity > 0
        return f"{'long' if long else 'short'} {name.value}"
    if name in (StrategyName.CALENDAR, StrategyName.DIAGONAL):
        options = [leg for leg in legs if isinstance(leg, OptionLeg)]
        later = max(options, key=lambda o: o.contract.expiry)
        side = "long" if later.quantity > 0 else "reverse"
        return f"{side} {later.contract.right.value} {name.value}"
    return _KIND_WORDS[name]


def shares_needed(legs: Sequence[Leg]) -> int:
    """Long shares that would cover a group's net short calls and net long puts."""
    net_calls = sum(o.quantity for o in legs if isinstance(o, OptionLeg) and o.contract.right is Right.CALL)
    net_puts = sum(o.quantity for o in legs if isinstance(o, OptionLeg) and o.contract.right is Right.PUT)
    return SHARES_PER_CONTRACT * max(0, -net_calls, net_puts)


def _classify_with_stock(shares: int, calls: list[OptionLeg], puts: list[OptionLeg]) -> StrategyName:
    lots, odd = divmod(shares, SHARES_PER_CONTRACT)
    if odd or lots <= 0 or len(calls) > 1 or len(puts) > 1:
        return StrategyName.CUSTOM
    if (calls and calls[0].quantity != -lots) or (puts and puts[0].quantity != lots):
        return StrategyName.CUSTOM
    if calls and puts:
        collar = puts[0].contract.strike < calls[0].contract.strike
        return StrategyName.COLLAR if collar else StrategyName.CUSTOM
    return StrategyName.COVERED_CALL if calls else StrategyName.PROTECTIVE_PUT


@dataclass
class _Slot:
    leg: Leg
    avg_price: Decimal
    remaining: int  # signed


class _Pool:
    """Held quantities still unclaimed, keyed by instrument."""

    def __init__(self, held: Sequence[HeldLeg]) -> None:
        self.account_id = held[0].account_id if held else ""
        self.slots: dict[str, _Slot] = {}
        for h in held:
            key = _key(h.leg)
            if key in self.slots:  # brokers net each symbol into one line
                raise ValueError(f"duplicate position line for {key}")
            self.slots[key] = _Slot(h.leg, h.avg_price, h.leg.quantity)

    def claim(self, legs: Sequence[Leg]) -> bool:
        """Take legs all still held in the same direction; mixed underlyings or more than two
        expiries go to step 2."""
        if len({underlying_of(leg) for leg in legs}) > 1:
            return False
        if len({leg.contract.expiry for leg in legs if isinstance(leg, OptionLeg)}) > 2:
            return False
        wanted: dict[str, int] = defaultdict(int)
        for leg in legs:
            wanted[_key(leg)] += leg.quantity
        for key, qty in wanted.items():
            slot = self.slots.get(key)
            if (
                qty == 0
                or slot is None
                or (slot.remaining > 0) != (qty > 0)
                or abs(slot.remaining) < abs(qty)
            ):
                return False
        for key, qty in wanted.items():
            self.slots[key].remaining -= qty
        return True

    def take(self, key: str, qty: int) -> Leg:
        slot = self.slots[key]
        slot.remaining -= qty
        return slot.leg.model_copy(update={"quantity": qty})

    def cover(self, legs: Sequence[Leg]) -> list[Leg]:
        """Add whole lots of free long shares to claimed legs that need them, as step 2 would."""
        symbol = underlying_of(legs[0])
        slot = self.slots.get(f"stock:{symbol}")
        free = slot.remaining // SHARES_PER_CONTRACT if slot and slot.remaining > 0 else 0
        held = sum(leg.quantity for leg in legs if isinstance(leg, StockLeg))
        lots = min(free, max(0, shares_needed(legs) - max(held, 0)) // SHARES_PER_CONTRACT)
        if not lots:
            return list(legs)
        self.take(f"stock:{symbol}", lots * SHARES_PER_CONTRACT)
        stock = StockLeg(symbol=symbol, quantity=held + lots * SHARES_PER_CONTRACT)
        return [stock, *(leg for leg in legs if isinstance(leg, OptionLeg))]

    def unclaimed(self) -> list[Leg]:
        return [
            s.leg.model_copy(update={"quantity": s.remaining}) for s in self.slots.values() if s.remaining
        ]

    def price(self, leg: Leg) -> Decimal:
        return self.slots[_key(leg)].avg_price

    def position(
        self, position_id: str, legs: Sequence[Leg], grouping: Grouping, opened_at: datetime | None
    ) -> Position:
        legs = list(legs)
        options = [leg for leg in legs if isinstance(leg, OptionLeg)]
        premium = net_premium([PricedLeg(o, self.price(o)) for o in options])
        return Position(
            id=position_id,
            account_id=self.account_id,
            strategy=strategy_for(legs, premium),
            opened_at=opened_at,
            entry_net_premium=premium,
            entry_prices=[self.price(leg) for leg in legs],
            exit_plan=None,
            status="open",
            grouping=grouping,
        )


def _group_rest(account_id: str, pool: _Pool) -> list[Position]:
    by_underlying: dict[str, dict[date, list[OptionLeg]]] = defaultdict(lambda: defaultdict(list))
    stock_symbols: set[str] = set()
    for leg in pool.unclaimed():
        if isinstance(leg, OptionLeg):
            by_underlying[leg.contract.underlying][leg.contract.expiry].append(leg)
        else:
            stock_symbols.add(leg.symbol)

    positions: list[Position] = []
    for underlying in sorted(by_underlying.keys() | stock_symbols):
        expiries = by_underlying.get(underlying, {})
        stock_key = f"stock:{underlying}"
        slot = pool.slots.get(stock_key)
        free_lots = slot.remaining // SHARES_PER_CONTRACT if slot and slot.remaining > 0 else 0
        needs = {e: shares_needed(group) // SHARES_PER_CONTRACT for e, group in expiries.items()}
        short_of_shares = sum(1 for n in needs.values() if n) > 1 and sum(needs.values()) > free_lots
        for expiry in sorted(expiries):
            options = sorted(expiries[expiry], key=lambda o: (o.contract.right, o.contract.strike))
            legs: list[Leg] = [pool.take(_key(o), o.quantity) for o in options]
            lots = min(free_lots, needs[expiry])
            if lots:
                free_lots -= lots
                legs.insert(0, pool.take(stock_key, lots * SHARES_PER_CONTRACT))
            unnamed = len(options) > 1 and classify(legs) is StrategyName.CUSTOM
            grouping: Grouping = "ambiguous" if (short_of_shares and needs[expiry]) or unnamed else "auto"
            positions.append(
                pool.position(f"{account_id}:{underlying}:{expiry.isoformat()}", legs, grouping, None)
            )
        if slot and slot.remaining:
            stock_leg = pool.take(stock_key, slot.remaining)
            positions.append(pool.position(f"{account_id}:{underlying}:stock", [stock_leg], "auto", None))
    return positions


def _key(leg: Leg) -> str:
    return leg.contract.occ_symbol if isinstance(leg, OptionLeg) else f"stock:{leg.symbol}"


def underlying_of(leg: Leg) -> str:
    return leg.contract.underlying if isinstance(leg, OptionLeg) else leg.symbol
