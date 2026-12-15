"""A trade's added risk against what's already held.

Added risk is how much the trade worsens the worst
case of the shares it pairs with. The trade's uncovered short calls (net short calls after its
own long calls) claim free whole lots of held shares, 100 per contract; shares already covering
a held position stay with it, as grouping does. Then, for max loss, bad-week loss and stress
loss alike:

    added = max(0, risk(trade + claimed shares) - risk(claimed shares alone))

A covered call on held shares adds about nothing; a short call with fewer than 100 free shares
is naked (whole lots only). Without claimed shares, added risk is the trade's own risk. Long
puts claim nothing, so a protective put is judged on its own premium.

The formula above compares two worst cases, and for shares both fall at a stock price of zero.
That hides risk elsewhere: 100 claimed shares, -2 C 100, +1 C 110 covers one call, but the call
spread left over can lose $1,000 above 110 while the worst case stays at zero. So when the trade
has legs beyond the calls its claimed shares cover, the rest is also scored on its own
(uncovered_rest), priced at the mids, and each number is the larger of the two. The covered calls
are the highest strikes, which leaves the rest its largest risk. Since a covered call never
worsens the shares' worst case, the rest's own risk is never below the combined figure.

Kinds of added risk:
- unlimited: the added max loss is Unbounded (naked calls, short straddles and strangles).
- stock-to-zero: the trade's own legs keep losing all the way to a stock price of zero (naked
  puts, buy-writes); the claimed shares' own downside is already held, so it doesn't count.
- capped: neither.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from opt_risk_desk.grouping import SHARES_PER_CONTRACT
from opt_risk_desk.market import spot_for
from opt_risk_desk.models import (
    Amount,
    Bounded,
    Leg,
    MarketSnapshot,
    MoneyRange,
    OptionLeg,
    Position,
    Right,
    ScenarioInputs,
    ScenarioKind,
    ScenarioRow,
    ScenarioView,
    StockLeg,
    StrategyName,
)
from opt_risk_desk.money import cents
from opt_risk_desk.payoff import loses_to_zero
from opt_risk_desk.scenarios import build_scenario_view


@dataclass(frozen=True)
class AddedRisk:
    claimed_shares: int
    max_loss: Amount
    bad_week: MoneyRange
    stress: Decimal | None  # None when the trade has neither unlimited nor stock-to-zero risk
    unlimited: bool
    stock_to_zero: bool
    spot: Decimal  # the price the claimed shares are valued from

    @property
    def capped(self) -> bool:
        return not self.unlimited and not self.stock_to_zero

    @property
    def worst_bad_week(self) -> Decimal:
        return max(self.bad_week.low, self.bad_week.mid, self.bad_week.high)

    def row_loss(self, row: ScenarioRow) -> Decimal:
        """The row's worst loss less what the claimed shares alone lose in it."""
        worst = max(Decimal(0), -min(row.pnl.low, row.pnl.mid, row.pnl.high))
        return max(Decimal(0), worst - self._shares_loss(row))

    def _shares_loss(self, row: ScenarioRow) -> Decimal:
        return cents(
            max(Decimal(0), -Decimal(self.claimed_shares) * self.spot * Decimal(repr(row.spot_move)))
        )


def free_shares(positions: Sequence[Position], symbol: str) -> int:
    """Long shares on `symbol` that cover no option: grouping's leftover STOCK positions."""
    return sum(
        leg.quantity
        for p in positions
        if p.status == "open" and p.strategy.name is StrategyName.STOCK and p.strategy.underlying == symbol
        for leg in p.strategy.legs
        if isinstance(leg, StockLeg) and leg.quantity > 0
    )


def claimed_shares(trade_legs: Sequence[Leg], free: int) -> int:
    """Whole lots of free shares for the trade's net short calls not covered by its own shares."""
    net_calls = sum(
        leg.quantity for leg in trade_legs if isinstance(leg, OptionLeg) and leg.contract.right is Right.CALL
    )
    own_lots = (
        max(0, sum(leg.quantity for leg in trade_legs if isinstance(leg, StockLeg))) // SHARES_PER_CONTRACT
    )
    wanted = max(0, -net_calls - own_lots)
    return min(wanted, max(free, 0) // SHARES_PER_CONTRACT) * SHARES_PER_CONTRACT


def trade_added_risk(
    inputs: ScenarioInputs, claimed: int, snapshot: MarketSnapshot
) -> tuple[ScenarioView, AddedRisk]:
    """The scenario view of the trade plus its claimed shares, and the trade's added risk:
    added_risk() on that view, or the larger of it and the uncovered rest scored on its own."""
    trade = inputs.trade
    view = build_scenario_view(inputs, held_shares=claimed)
    added = added_risk(view, trade.legs, claimed, snapshot, inputs.now)
    rest = uncovered_rest(trade.legs, claimed) if claimed else []
    if rest:
        alone = trade.model_copy(
            update={"legs": rest, "order_type": "market", "limit_price": None, "price_effect": None}
        )
        rest_view = build_scenario_view(inputs.model_copy(update={"trade": alone}))
        added = larger(added, added_risk(rest_view, rest, 0, snapshot, inputs.now))
    return view, added


def uncovered_rest(trade_legs: Sequence[Leg], claimed: int) -> list[Leg]:
    """The trade's legs less the short calls the claimed shares cover (highest strikes first)."""
    lots = claimed // SHARES_PER_CONTRACT
    shorts = sorted(
        (leg for leg in trade_legs if isinstance(leg, OptionLeg) and leg.contract.right is Right.CALL),
        key=lambda leg: leg.contract.strike,
        reverse=True,
    )
    covered: dict[str, int] = {}
    for leg in shorts:
        if lots == 0:
            break
        if leg.quantity < 0:
            take = min(lots, -leg.quantity)
            covered[leg.contract.occ_symbol] = covered.get(leg.contract.occ_symbol, 0) + take
            lots -= take
    rest: list[Leg] = []
    for leg in trade_legs:
        if isinstance(leg, OptionLeg) and leg.contract.occ_symbol in covered:
            qty = leg.quantity + covered.pop(leg.contract.occ_symbol)
            if qty != 0:
                rest.append(leg.model_copy(update={"quantity": qty}))
        else:
            rest.append(leg)
    return rest


def larger(a: AddedRisk, b: AddedRisk) -> AddedRisk:
    """Field by field, the larger of two added risks; an Unbounded max loss wins."""
    if a.max_loss.kind == "unbounded":
        max_loss: Amount = a.max_loss
    elif b.max_loss.kind == "unbounded":
        max_loss = b.max_loss
    else:
        max_loss = Bounded(amount=max(a.max_loss.amount, b.max_loss.amount))
    stresses = [x for x in (a.stress, b.stress) if x is not None]
    unlimited = max_loss.kind == "unbounded"
    stock_to_zero = a.stock_to_zero or b.stock_to_zero
    return AddedRisk(
        claimed_shares=a.claimed_shares,
        max_loss=max_loss,
        bad_week=MoneyRange(
            low=max(a.bad_week.low, b.bad_week.low),
            mid=max(a.bad_week.mid, b.bad_week.mid),
            high=max(a.bad_week.high, b.bad_week.high),
        ),
        stress=max(stresses) if stresses and (unlimited or stock_to_zero) else None,
        unlimited=unlimited,
        stock_to_zero=stock_to_zero,
        spot=a.spot,
    )


def added_risk(
    view: ScenarioView, trade_legs: Sequence[Leg], claimed: int, snapshot: MarketSnapshot, now: datetime
) -> AddedRisk:
    """`view` is the scenario view of the trade plus the `claimed` shares (build_scenario_view)."""
    expiry = min(leg.contract.expiry for leg in trade_legs if isinstance(leg, OptionLeg))
    spot = Decimal(str(round(spot_for(snapshot, expiry, now).price, 4)))
    shares = Decimal(claimed)

    if view.max_loss.kind == "unbounded":
        max_loss: Amount = view.max_loss
    else:
        max_loss = Bounded(amount=cents(max(Decimal(0), view.max_loss.amount - shares * spot)))

    def shares_worst(kinds: set[ScenarioKind]) -> Decimal:
        moves = [Decimal(repr(r.spot_move)) for r in view.rows if r.kind in kinds]
        return cents(max([Decimal(0), *(-shares * spot * m for m in moves)]))

    grid_shares = shares_worst({ScenarioKind.GRID})
    bw = view.bad_week_loss
    bad_week = MoneyRange(
        low=max(Decimal(0), bw.low - grid_shares),
        mid=max(Decimal(0), bw.mid - grid_shares),
        high=max(Decimal(0), bw.high - grid_shares),
    )
    stress: Decimal | None = None
    if view.stress_loss is not None:
        stress = max(Decimal(0), view.stress_loss.loss - shares_worst({ScenarioKind.STRESS}))
    stock_to_zero = loses_to_zero(trade_legs)
    unlimited = max_loss.kind == "unbounded"
    return AddedRisk(
        claimed_shares=claimed,
        max_loss=max_loss,
        bad_week=bad_week,
        stress=stress if (unlimited or stock_to_zero) else None,
        unlimited=unlimited,
        stock_to_zero=stock_to_zero,
        spot=spot,
    )
