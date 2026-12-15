"""Trades that close or reduce a held option.

A trade that takes the other side of a held option leg is measured by the change it makes to
the positions it touches, not as a new trade.

- Touched positions: the open positions holding a leg the trade takes the other side of. Their
  legs are "before"; before plus the trade's legs, netted contract by contract, are "after".
- Max loss is exact: the worst case at expiry over every kink and a stock price of zero, plus
  what the trade receives or pays, measured from the touched positions' mark now, so closing a
  put spread at its mark goes from the spread's max loss from here to $0.
- Bad-week and stress loss come from the account roll-up (account.py) of the before and
  after legs at the mids.
- The trade reduces risk when no figure rises and it opens no new option, judged at the mids
  so the bid-ask cost of getting out never reads as new risk. A trade that leaves nothing
  behind always reduces risk.
- Otherwise the rise is the trade's added risk. Offsets from other, untouched positions never
  count against it.
- Each new loss is measured alone too: what the trade opens beyond the held legs (`new_legs`)
  is scored as an opening trade against the shares free to cover it, and the larger figure
  counts. So buying back a naked call doesn't pay for a naked put.

Rolls: a trade that closes held legs and opens others is measured the same way. For a full
roll, `max_loss_after` is the new legs' own max loss. The impact also says what closing the
held legs realizes against their entry prices, at the closed legs' mids.

Two expiries: the positions a trade touches, the trade and what it leaves may each hold legs on
two expiries (a calendar or diagonal, or a roll into or out of one; more are refused). Their
worst case is then the worst over every way the front legs can settle at the front expiry, held
to the later one (payoff.settlements), as an opening calendar's max loss is; one expiry is the
one way there is. Dividends going ex between the two expiries are owed on short shares the front
legs deliver, never credited, as for an opening trade.

A limit order that only closes says what it realizes at its limit (`realized_at_limit`) beside the
mids' figure, and what it leaves at risk is measured from the mids, so the limit's cost against them
counts once, as realized. A trade that leaves nothing open has $0 at risk after it. A roll's or a
market order's figures are measured at the mids.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from opt_risk_desk.account import BookRisk, book_risk
from opt_risk_desk.incremental import AddedRisk
from opt_risk_desk.market import MissingMarketData, quote_for, spot_for
from opt_risk_desk.models import (
    Amount,
    Bounded,
    ClosingImpact,
    Dividend,
    Leg,
    MarketSnapshot,
    MoneyRange,
    OptionLeg,
    Position,
    StockLeg,
    TradeSpec,
    Unbounded,
)
from opt_risk_desk.money import cents
from opt_risk_desk.payoff import (
    PricedLeg,
    Settlement,
    front_expiry,
    is_two_expiry,
    loses_to_zero,
    settlements,
    slope_above_top,
)
from opt_risk_desk.scenarios import package_value, trade_entry_prices

_ZERO = Decimal(0)


def touched_positions(trade_legs: Sequence[Leg], positions: Sequence[Position]) -> list[Position]:
    """Open positions holding an option leg the trade takes the other side of."""
    against = {leg.contract.occ_symbol: leg.quantity for leg in trade_legs if isinstance(leg, OptionLeg)}
    out: list[Position] = []
    for p in positions:
        if p.status != "open":
            continue
        if any(
            isinstance(leg, OptionLeg) and against.get(leg.contract.occ_symbol, 0) * leg.quantity < 0
            for leg in p.strategy.legs
        ):
            out.append(p)
    return out


def net_legs(legs: Sequence[Leg]) -> list[Leg]:
    """Legs summed contract by contract (shares by symbol), dropping what nets to zero."""
    order: list[str] = []
    first: dict[str, Leg] = {}
    total: dict[str, int] = {}
    for leg in legs:
        key = _key(leg)
        if key not in first:
            order.append(key)
            first[key] = leg
            total[key] = 0
        total[key] += leg.quantity
    return [first[k].model_copy(update={"quantity": total[k]}) for k in order if total[k] != 0]


@dataclass(frozen=True)
class Closing:
    impact: ClosingImpact
    after_legs: list[Leg]  # what the touched positions become
    added: AddedRisk | None  # the rise, when the trade doesn't reduce risk
    notes: list[str]
    opened: list[Leg]  # what the trade opens beyond the held legs, judged alone as well


def judge_closing(
    trade: TradeSpec, touched: Sequence[Position], snapshot: MarketSnapshot, now: datetime
) -> Closing:
    """Raises MissingMarketData when the trade's own price can't be found (a market order with
    no two-sided quote): without it even the exact max loss is unknown."""
    before = [leg for p in touched for leg in p.strategy.legs]
    after = net_legs([*before, *trade.legs])
    notes: list[str] = []

    cash = _trade_cash(trade, snapshot, now)  # what the trade receives, + credit / - debit
    try:
        cash_mid = _trade_cash(at_mid(trade), snapshot, now)
    except MissingMarketData:
        cash_mid = cash
    try:
        mark: Decimal | None = _mark(before, snapshot, now)
    except MissingMarketData:
        mark = None
        notes.append("the touched positions have no two-sided quotes; max loss is measured from $0")
    base = mark or _ZERO
    divs = snapshot.dividends
    loss_before = _worst_loss(before, _ZERO, base, divs)
    closed = closed_legs(touched, trade.legs)
    opened = new_legs(before, after)
    at_limit = realized_at_limit(trade, closed, cash) if not opened else None
    # A limit order that only closes: what it leaves at risk is measured from the mids, since the
    # limit's cost against them is realized, not a loss that could still happen (it shows in
    # `realized_at_limit`). Nothing left open is nothing at risk.
    after_cash = cash if at_limit is None else cash_mid
    loss_after = _worst_loss(after, after_cash, base, divs) if after else _ZERO
    rises_max = _max_rise(before, after, cash_mid, _ZERO, divs) != Bounded(amount=_ZERO)

    books: tuple[BookRisk, BookRisk | None] | None
    try:
        books = (book_risk(before, snapshot, now), book_risk(after, snapshot, now) if after else None)
    except MissingMarketData as exc:
        books = None
        notes.append(f"bad-week and stress loss couldn't be priced ({exc})")
    if books is not None:
        b, a = books
        bw_before, bw_after = b.worst_bad_week, (a.worst_bad_week if a else _ZERO)
        st_before, st_after = b.stress, (a.stress if a else _ZERO)
        rises_grid = bw_after > bw_before or (st_after or _ZERO) > (st_before or _ZERO)
    else:
        bw_before = bw_after = st_before = st_after = None
        rises_grid = False

    opens = any(isinstance(leg, OptionLeg) for leg in opened)  # a new option is judged alone
    reduces = not after or not (rises_max or rises_grid or opens)
    impact = ClosingImpact(
        position_ids=[p.id for p in touched],
        max_loss_before=_amount(loss_before),
        max_loss_after=_amount(loss_after),
        bad_week_before=bw_before,
        bad_week_after=bw_after,
        stress_before=st_before,
        stress_after=st_after,
        reduces_risk=reduces,
        realized=realized(closed, snapshot),
        realized_at_limit=at_limit,
        rolls=bool(closed) and opens,
    )
    added = None
    if not reduces:
        added = _rise(_max_rise(before, after, cash, base, divs), loss_after, books, after, snapshot, now)
    return Closing(impact=impact, after_legs=after, added=added, notes=notes, opened=opened)


# --- the rise --------------------------------------------------------------------------


def _rise(
    max_loss: Amount,
    loss_after: Decimal | Unbounded,
    books: tuple[BookRisk, BookRisk | None] | None,
    after: Sequence[Leg],
    snapshot: MarketSnapshot,
    now: datetime,
) -> AddedRisk:
    zero = MoneyRange(low=_ZERO, mid=_ZERO, high=_ZERO)
    bad_week, stress = zero, None
    if books is not None:
        b, a = books
        if a is not None:
            bad_week = MoneyRange(
                low=max(_ZERO, a.bad_week.low - b.bad_week.low),
                mid=max(_ZERO, a.bad_week.mid - b.bad_week.mid),
                high=max(_ZERO, a.bad_week.high - b.bad_week.high),
            )
            if a.stress is not None:
                stress = max(_ZERO, a.stress - (b.stress or _ZERO))
    unlimited = isinstance(loss_after, Unbounded)  # stress applies while the after legs are unlimited
    stock_to_zero = loses_to_zero(after)
    expiry = front_expiry(after) if any(isinstance(leg, OptionLeg) for leg in after) else None
    mid = float(snapshot.underlying.mid or 0)
    spot = spot_for(snapshot, expiry, now).price if expiry is not None else mid
    return AddedRisk(
        claimed_shares=0,
        max_loss=max_loss,
        bad_week=bad_week,
        stress=stress if (unlimited or stock_to_zero) else None,
        unlimited=unlimited,
        stock_to_zero=stock_to_zero,
        spot=Decimal(str(round(spot, 4))),
    )


# --- exact numbers ---------------------------------------------------------------------


def _worst_loss(
    legs: Sequence[Leg], cash: Decimal, mark: Decimal, dividends: Sequence[Dividend] = ()
) -> Decimal | Unbounded:
    """The most the legs plus `cash` can lose at expiry (the later one, over every way the front
    legs settle, on two expiries), measured from `mark` (signed: negative is a sure gain).
    Unbounded when some way falls without limit above the top strike; the steepest is reported.
    `dividends` are the snapshot's: those going ex between the two expiries are owed on short
    shares the front legs deliver, as for an opening trade."""
    if not legs:
        return cents(mark - cash)
    ways = _ways(legs, dividends)
    down = min(slope_above_top(w.legs) for w in ways)
    if down < 0:
        return Unbounded(from_price=_top(ways), per_dollar=-down)
    worst = min(w.pnl(k) for w in ways for k in _kinks(w))
    return cents(mark - worst - cash)


def _max_rise(
    before: Sequence[Leg],
    after: Sequence[Leg],
    cash: Decimal,
    mark: Decimal,
    dividends: Sequence[Dividend] = (),
) -> Amount:
    """How much the worst case at expiry rises from before to after (plus `cash`), $0 when it
    doesn't. Two unbounded losses with the same slope differ by a constant above every strike."""
    lb, la = _worst_loss(before, _ZERO, mark, dividends), _worst_loss(after, cash, mark, dividends)
    if isinstance(la, Unbounded):
        if not isinstance(lb, Unbounded):
            return la
        steeper = la.per_dollar - lb.per_dollar
        if steeper > 0:
            return la.model_copy(update={"per_dollar": steeper})
        if steeper < 0:
            return Bounded(amount=_ZERO)
        far = max(leg.contract.strike for leg in [*before, *after] if isinstance(leg, OptionLeg))
        gap = _far_loss(after, cash, mark, far, dividends) - _far_loss(before, _ZERO, mark, far, dividends)
        return Bounded(amount=cents(max(_ZERO, gap)))
    if isinstance(lb, Unbounded):
        return Bounded(amount=_ZERO)
    return Bounded(amount=cents(max(_ZERO, la - lb)))


def _ways(legs: Sequence[Leg], dividends: Sequence[Dividend] = ()) -> list[Settlement]:
    """Every way the legs can stand at the last expiry, entered at $0: one on one expiry. On two,
    dividends going ex after the front expiry and on or before the later one are owed on short
    shares the front legs deliver (as `scenarios._view_under` passes them to `analyze`)."""
    priced = [PricedLeg(leg, _ZERO) for leg in legs]
    if not is_two_expiry(legs):
        return [Settlement(legs=priced, cash=_ZERO)]
    days = [leg.contract.expiry for leg in legs if isinstance(leg, OptionLeg)]
    front, last = min(days), max(days)
    between = sum((d.amount for d in dividends if front < d.ex_date <= last), _ZERO)
    return settlements(priced, between)


def _kinks(way: Settlement) -> set[Decimal]:
    return {_ZERO} | {p.leg.contract.strike for p in way.legs if isinstance(p.leg, OptionLeg)}


def _top(ways: Sequence[Settlement]) -> Decimal:
    return max(max(_kinks(w)) for w in ways)


def _far_loss(
    legs: Sequence[Leg], cash: Decimal, mark: Decimal, far: Decimal, dividends: Sequence[Dividend] = ()
) -> Decimal:
    """The loss at `far` (at or above every strike) of the ways that fall fastest above it: the
    ones that are the worst case far enough up."""
    ways = _ways(legs, dividends)
    down = min(slope_above_top(w.legs) for w in ways)
    return mark - min(w.pnl(far) for w in ways if slope_above_top(w.legs) == down) - cash


def closed_legs(touched: Sequence[Position], trade_legs: Sequence[Leg]) -> list[tuple[Leg, Decimal]]:
    """The part of each held leg the trade closes, signed as held, with its entry price per share.
    A contract held in two touched positions is closed from the first one first."""
    against = {_key(leg): leg.quantity for leg in trade_legs}
    out: list[tuple[Leg, Decimal]] = []
    for p in touched:
        for leg, entry in zip(p.strategy.legs, p.entry_prices, strict=True):
            left = against.get(_key(leg), 0)
            if left * leg.quantity >= 0:
                continue
            part = -left if abs(left) < abs(leg.quantity) else leg.quantity  # signed as held
            against[_key(leg)] = left + part
            out.append((leg.model_copy(update={"quantity": part}), entry))
    return out


def realized(closed: Sequence[tuple[Leg, Decimal]], snapshot: MarketSnapshot) -> Decimal | None:
    """What closing the legs at their mids makes against their entry prices; None without a mid."""
    total = _ZERO
    for leg, entry in closed:
        if isinstance(leg, StockLeg):
            mid = snapshot.underlying.mid
            size = 1
        else:
            try:
                mid = quote_for(snapshot, leg.contract).quote.mid
            except MissingMarketData:
                return None
            size = leg.contract.multiplier
        if mid is None:
            return None
        total += leg.quantity * size * (mid - entry)
    return cents(total)


def realized_at_limit(
    trade: TradeSpec, closed: Sequence[tuple[Leg, Decimal]], cash: Decimal
) -> Decimal | None:
    """What a trade that only closes held legs (it opens nothing) realizes if
    it fills at its limit: the cash it receives (+) or pays (-) at the limit, against what the
    closed legs were opened for. None for a market order, which has no price of its own."""
    if trade.order_type != "limit" or trade.limit_price is None or trade.price_effect is None:
        return None
    opened_for = sum(
        (
            Decimal(leg.quantity) * (1 if isinstance(leg, StockLeg) else leg.contract.multiplier) * entry
            for leg, entry in closed
        ),
        _ZERO,
    )
    return cents(cash - opened_for)


def new_legs(before: Sequence[Leg], after: Sequence[Leg]) -> list[Leg]:
    """What the trade opens: per contract, the part of the after quantity beyond what was held
    on the same side."""
    held = {_key(leg): leg.quantity for leg in before}
    out: list[Leg] = []
    for leg in after:
        was = held.get(_key(leg), 0)
        extra = leg.quantity if was * leg.quantity <= 0 else leg.quantity - was
        if extra * leg.quantity > 0:
            out.append(leg.model_copy(update={"quantity": extra}))
    return out


def _key(leg: Leg) -> str:
    return leg.contract.occ_symbol if isinstance(leg, OptionLeg) else f"stock:{leg.symbol}"


def _amount(loss: Decimal | Unbounded) -> Amount:
    return loss if isinstance(loss, Unbounded) else Bounded(amount=max(_ZERO, loss))


def _trade_cash(trade: TradeSpec, snapshot: MarketSnapshot, now: datetime) -> Decimal:
    return cents(-package_value(trade.legs, trade_entry_prices(trade, snapshot, now)))


def at_mid(trade: TradeSpec) -> TradeSpec:
    """The trade as a market order, valued at the mids."""
    return trade.model_copy(update={"order_type": "market", "limit_price": None, "price_effect": None})


def _mark(legs: Sequence[Leg], snapshot: MarketSnapshot, now: datetime) -> Decimal:
    """The legs at their mids now; shares at the stock's mid, else the spot options imply."""
    total = _ZERO
    for leg in legs:
        if isinstance(leg, StockLeg):
            mid = snapshot.underlying.mid
            if mid is None:
                expiry = front_expiry(legs)
                mid = Decimal(str(round(spot_for(snapshot, expiry, now).price, 4)))
            total += leg.quantity * mid
            continue
        q = quote_for(snapshot, leg.contract).quote.mid
        if q is None:
            raise MissingMarketData(f"no two-sided quote for {leg.contract.occ_symbol.strip()}")
        total += leg.quantity * leg.contract.multiplier * q
    return cents(total)
