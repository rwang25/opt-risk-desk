"""Scenario grid, earnings and stress rows, and the ScenarioView.

Defaults:
- Grid: stock moves of -2, -1, 0, +1, +2 standard deviations of the implied move over the
  horizon (5 trading days, or to expiry if sooner), each instantly and at horizon end.
- Implied move: spot * ATM vol * sqrt(trading days / 252).
- Volatility response (VolRange low/mid/high): down moves add about 2.5 vol points per SD,
  up moves subtract about 1; low is half the middle, high about double (vol.py). A rise on a
  down move lifts strikes below the forward more, by the underlying's fitted skew factor.
- Stress rows (unlimited or stock-to-zero risk only): +/-2 SD with vol up, largest one-day
  move in recent years, gap floor (25% single stocks, 10% broad ETFs), 2.5x the implied
  move when the position spans earnings.
- Odds: risk-neutral, from option prices: the chance of ending below a price is the slope of
  European put prices across strikes on the expiry's volatility curve, skew included, with
  dividends coming off the spot as the pricer escrows them (vol.py). Grid odds use the
  same curve over the horizon; earnings odds use the event move as a flat volatility.

How values are anchored. The current mark is the value at mid quotes. Scenario values are
the mark plus the model's change from now: value = mark + model(scenario) - model(now). That
way the no-move row is exactly the mark, and a model that is a few cents off the quotes
shifts nothing. At or after expiry there is no model: the value is intrinsic, exactly.
P&L is against the mark for a held position and against the entry for a new trade (the
limit price when there is one, else mid), so a new trade's P&L includes paying the spread.

A view describes one set of legs on its own; incremental.py measures a trade against current
holdings.
"""

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from functools import reduce
from itertools import pairwise
from typing import Literal, cast

import numpy as np

from opt_risk_desk.calendar import (
    NEW_YORK,
    add_trading_days,
    session_close,
    trading_days_before,
    trading_days_between,
)
from opt_risk_desk.earnings import EventMove, event_time, implied_event_move
from opt_risk_desk.grouping import strategy_for, underlying_of
from opt_risk_desk.market import (
    MissingMarketData,
    Spot,
    VolCurve,
    cash_dividends,
    dividends_going_ex,
    expiry_time,
    forward_price,
    kept,
    quote_for,
    right_of,
    snapshot_ids,
    spot_for,
    vol_curve,
    years_between,
)
from opt_risk_desk.models import (
    BetView,
    BreakEvenMove,
    Curve,
    DataQuality,
    DaysBeforeExpiryTrigger,
    EarningsView,
    Event,
    EventImpact,
    EventType,
    ExitDateView,
    ExitLevel,
    ExitPlan,
    ExpiryOutcome,
    FrontExpiryView,
    HoldEffects,
    Horizon,
    ImpliedMove,
    Leg,
    LegVol,
    MarketSnapshot,
    Methodology,
    MoneyRange,
    OptionContract,
    OptionLeg,
    OptionQuote,
    Position,
    Right,
    ScenarioFlag,
    ScenarioInputs,
    ScenarioKind,
    ScenarioRow,
    ScenarioView,
    Sensitivities,
    SideLean,
    StockLeg,
    StressResult,
    TradeSpec,
    UnderlyingPriceTrigger,
    VolRange,
)
from opt_risk_desk.money import cents, usd
from opt_risk_desk.payoff import (
    PricedLeg,
    Stretch,
    UnsupportedStructure,
    analyze,
    is_two_expiry,
    loses_to_zero,
    stretches,
)
from opt_risk_desk.pricing import FloatArray, american_prices_side_by_side
from opt_risk_desk.rates import snapshot_rate
from opt_risk_desk.vol import (
    VolResponse,
    chance_below,
    grid_vol_shift,
    implied_move_fraction,
    responses_for,
    shifted,
    skew_factor,
    stress_vol_shift,
)

HORIZON_DAYS = 5
GRID_SDS = (-2, -1, 0, 1, 2)
GRID_POINTS = 61
STRESS_SDS = 2.0
GAP_FLOOR_STOCK, GAP_FLOOR_ETF = 0.25, 0.10
# Broad index ETFs get the smaller gap floor.
BROAD_ETFS = frozenset({"SPY", "QQQ", "IWM", "DIA", "VOO", "IVV", "VTI", "RSP", "MDY"})
EARNINGS_STRESS = 2.5
# The break-even move (BetView): the search runs to 10% a day, and a trading day passing is a
# calendar day's decay x 365/252, so weekends are spread over the week's trading days.
MAX_BREAK_EVEN_MOVE = 0.10
TRADING_DAY = timedelta(days=365 / 252)

METHODOLOGY = Methodology(
    pricing_model=(
        "American options on a Leisen-Reimer binomial tree (151 steps; 301-601 with a node on the "
        "exercise deadline when a dividend goes ex before expiry) with discrete cash dividends "
        "(escrowed model, captured only by exercising by the close before the ex-date); values are "
        "anchored to the mid-quote mark; at expiry, intrinsic value."
    ),
    vol_assumptions=(
        "Each leg keeps its own implied volatility, then shifts with the stock: down moves add 2.5 vol "
        "points per standard deviation and up moves subtract 1, unless a fit to the underlying's "
        "history is recorded. When volatility rises on a down move, strikes below the forward rise "
        "more the further out they are, by a factor fit the same way (none until a fit is recorded). "
        "Low takes half that response, high double. The 2 SD stress rows assume volatility rises "
        "either way, the up row without the extra rise below the forward; the gap "
        "and largest-day rows follow the same rule as the grid. Earnings rows drop volatility to the "
        "expected post-event level for the position's expiry (no drop when only the straddle is available); "
        "the 2.5x earnings stress spans no drop to the full drop. Odds come from the slope of "
        "European put prices across strikes on the volatility curve, so the skew counts."
    ),
    scenario_definitions=(
        "Grid: stock moves of -2 to +2 standard deviations of the move implied by option prices over "
        "5 trading days (or to expiry if sooner), right away and at the end of that horizon. Earnings: "
        "no move and 1x and 2x the implied earnings move, just after the report. Stress (unlimited or "
        "stock-to-zero risk only): 2 SD with volatility up at the end of the horizon; right away, the "
        "largest one-day move in about five years and a gap of 25% (10% for broad ETFs); and 2.5x "
        "the implied earnings move just after the report. Exit date (an exit plan with a time exit only): "
        "-2 to +2 standard deviations of the lognormal move to that day's close, with the grid's "
        "volatility response; a report before then adds its implied move and the volatility drop."
    ),
    disclosure=(
        "Odds are risk-neutral, implied by option prices, not forecasts. Scenario values are "
        "hypothetical model results; real fills, gaps and volatility can be worse. A stress loss is "
        "not a maximum."
    ),
)


@dataclass(frozen=True)
class _Leg:
    leg: Leg
    quote: OptionQuote | None  # None for stock
    vol: float  # 0 for stock
    skew: float = 1.0  # how much more than at the money this strike's volatility rises (vol.py)


@dataclass(frozen=True)
class _Point:
    spot: float
    at: datetime
    shift: float  # volatility shift, decimal
    later_shift: float = 0.0  # a further shift on the later expiry's legs only (two expiries)


class _Book:
    """The legs of one position with what's needed to reprice them anywhere, anytime."""

    def __init__(self, legs: Sequence[_Leg], snapshot: MarketSnapshot, spot: float) -> None:
        self.legs = list(legs)
        self.snapshot = snapshot
        self.spot = spot  # where the stock is now; scenario points below it are down moves
        expiries = {x.quote.contract.expiry for x in legs if x.quote is not None}
        self.front = min(expiries)
        # The later expiry of a calendar or diagonal; None on one expiry.
        self.later = max(expiries) if len(expiries) > 1 else None
        # The first expiry: the horizon, the break-even day and the like stop here.
        self.expiry = expiry_time(self.front)

    def model(self, points: Sequence[_Point]) -> list[float]:
        """Whole-position model value at each point, batched by valuation time."""
        out = [0.0] * len(points)
        by_time: dict[datetime, list[int]] = defaultdict(list)
        for i, p in enumerate(points):
            by_time[p.at].append(i)
        for at, idx in by_time.items():
            spots = np.array([points[i].spot for i in idx])
            shifts = np.array([points[i].shift for i in idx])
            later = np.array([points[i].later_shift for i in idx]) if self.later is not None else None
            total = np.zeros(len(idx))
            for x, values in zip(self.legs, self._unit_values(spots, at, shifts, later), strict=True):
                total += x.leg.quantity * values
            for i, v in zip(idx, total, strict=True):
                out[i] = float(v)
        return out

    def _unit_values(
        self, spots: np.ndarray, at: datetime, shifts: np.ndarray, later: np.ndarray | None = None
    ) -> list[np.ndarray]:
        """Each leg's value per contract (per share for stock) at these points, in leg order. The
        later expiry's legs take `later` on top of `shifts` (two expiries only)."""
        store = kept("units")  # a held position's mark and from-entry views price the same points
        ids, held = snapshot_ids(self.snapshot)
        out: dict[int, np.ndarray] = {}
        keys: dict[int, tuple[object, ...]] = {}
        todo: dict[tuple[date, Right], list[tuple[int, OptionContract]]] = defaultdict(list)
        for i, x in enumerate(self.legs):
            if x.quote is None:
                out[i] = spots
                continue
            c = x.quote.contract
            leg_shifts = shifts + later if later is not None and c.expiry == self.later else shifts
            keys[i] = key = (*ids, c, x.vol, x.skew, self.spot, at, spots.tobytes(), leg_shifts.tobytes())
            if store is not None and (hit := store.get(key)) is not None:
                out[i] = cast(FloatArray, hit[1])
            else:
                todo[(c.expiry, c.right)].append((i, c))
        for (expiry, _), group in todo.items():
            group_shifts = shifts + later if later is not None and expiry == self.later else shifts
            priced = self._priced([(self.legs[i], c) for i, c in group], spots, at, group_shifts)
            for (i, _), values in zip(group, priced, strict=True):
                if store is not None:
                    values.flags.writeable = False  # shared by every caller in this calculation
                    store[keys[i]] = (held, values)
                out[i] = values
        return [out[i] for i in range(len(self.legs))]

    def _priced(
        self, xs: Sequence[tuple[_Leg, OptionContract]], spots: np.ndarray, at: datetime, shifts: np.ndarray
    ) -> list[np.ndarray]:
        """Legs on one expiry and right priced in one tree (pricing.american_prices_side_by_side)."""
        c = xs[0][1]
        down = spots < self.spot
        end = expiry_time(c.expiry)
        years = years_between(at, end)
        prices = american_prices_side_by_side(
            spots,
            [float(contract.strike) for _, contract in xs],
            [shifted(x.vol, shifts, x.skew, down) for x, _ in xs],
            years,
            snapshot_rate(self.snapshot, years),
            right_of(c),
            cash_dividends(self.snapshot, at, end),
        )
        return [price * contract.multiplier for price, (_, contract) in zip(prices, xs, strict=True)]


@dataclass(frozen=True)
class _Entry:
    prices: list[Decimal]  # per share, aligned with the legs
    base_is_mark: bool  # held position: P&L against the mark; new trade: against entry


def build_scenario_view(inputs: ScenarioInputs, held_shares: int = 0) -> ScenarioView:
    """The scenario view of the proposed trade, plus `held_shares` already-held shares it pairs
    with (its short calls' cover, from incremental.py), valued from the current spot so
    their P&L starts at zero."""
    trade = inputs.trade
    underlyings = {underlying_of(leg) for leg in trade.legs}
    if len(underlyings) != 1:
        raise UnsupportedStructure("a trade must be on one underlying")
    symbol = underlyings.pop()
    snapshot = _snapshot_for(inputs.market, symbol)
    entry = _new_trade_entry(trade, snapshot, inputs.now)
    legs: list[Leg] = list(trade.legs)
    if held_shares:
        expiry = min(leg.contract.expiry for leg in trade.legs if isinstance(leg, OptionLeg))
        spot = spot_for(snapshot, expiry, inputs.now)
        legs.append(StockLeg(symbol=symbol, quantity=held_shares))
        entry = _Entry(prices=[*entry.prices, Decimal(str(round(spot.price, 4)))], base_is_mark=False)
    plan = trade.exit_plan or inputs.default_exit_plan
    view = _view(legs, entry, snapshot, inputs.events, inputs.now, plan, bet=True)
    return view.model_copy(update={"held_shares": held_shares})


def position_view(
    position: Position,
    snapshot: MarketSnapshot,
    events: Sequence[Event],
    now: datetime,
    *,
    from_entry: bool = False,
    bet: bool = False,
) -> ScenarioView:
    """The scenario view of a held position, P&L against its current mark; with `from_entry`,
    against what was paid or received, as P&L exit rules count it."""
    if position.strategy.expiry is None:
        raise UnsupportedStructure("a stock-only position has no option scenarios")
    entry = _Entry(prices=list(position.entry_prices), base_is_mark=not from_entry)
    return _view(position.strategy.legs, entry, snapshot, events, now, position.exit_plan, bet=bet)


@dataclass(frozen=True)
class _Ctx:
    """What every scenario row needs: the book, where P&L is measured from, and the horizon."""

    legs: list[Leg]
    book: _Book
    snapshot: MarketSnapshot
    spot: float
    now: datetime
    today: date
    # Mark minus the model's value now, by the expiry after which it no longer applies: the whole
    # position's on one expiry; on two, the front legs' (and any shares') then the later legs'.
    anchors: tuple[tuple[datetime, float], ...]
    base: float  # what P&L is measured against
    curve: VolCurve
    atm: float
    move: float  # one SD over the horizon, as a fraction
    days: int
    horizon_at: datetime
    exit_levels: list[ExitLevel]
    notes: list[str]  # the view's data notes; odds held in range add one
    response: VolResponse  # how this underlying's volatility moves with it
    # Two expiries: the later expiry's at-the-money volatility and years to it (0 on one expiry),
    # for its own post-earnings drop (`_later_drop`).
    later_atm: float = 0.0
    later_years: float = 0.0

    def values(self, points: Sequence[_Point]) -> list[float]:
        model = self.book.model(points)
        out: list[float] = []
        for m, p in zip(model, points, strict=True):
            for end, anchor in self.anchors:
                if p.at < end:
                    m += anchor
            out.append(m)
        return out

    def row(
        self,
        id_: str,
        kind: ScenarioKind,
        label: str,
        spot_move: float,
        at: datetime,
        vol_shift: VolRange,
        odds: float | None = None,
        values: Sequence[float] | None = None,  # low, mid, high, when already priced
        later: Sequence[float] = (0.0, 0.0, 0.0),  # a further shift on the later legs, per column
    ) -> ScenarioRow:
        target = self.target(spot_move)
        if values is None:
            shifts = (vol_shift.low, vol_shift.mid, vol_shift.high)
            values = self.values([_Point(target, at, s, x) for s, x in zip(shifts, later, strict=True)])
        return ScenarioRow(
            id=id_,
            kind=kind,
            label=label,
            spot_move=spot_move,
            spot_price=usd(target),
            vol_shift=vol_shift,
            days_forward=0
            if at == self.now
            else trading_days_between(self.today, at.astimezone(NEW_YORK).date()),
            value=_range(values),
            pnl=_range([v - self.base for v in values]),
            odds_beyond=odds,
            flags=_flags(self, target, at, spot_move, kind),
        )

    def target(self, spot_move: float) -> float:
        return max(self.spot * (1 + spot_move), 0.01)

    def chance_below(self, target: float, at: datetime, flat_vol: float | None = None) -> float:
        """Risk-neutral chance the stock is below `target` at `at`, from this expiry's volatility
        curve and its slope (`flat_vol` replaces the curve), less dividends paid by then. A skew
        too steep for option prices to allow is held in [0, 1] and said in the notes."""
        years = years_between(self.now, at)
        rate = snapshot_rate(self.snapshot, years)
        divs = sum(d.amount * math.exp(-rate * d.years) for d in cash_dividends(self.snapshot, self.now, at))
        if flat_vol is None:
            vol, slope = self.curve.at(target), self.curve.slope(target)
        else:
            vol, slope = flat_vol, 0.0
        chance = chance_below(self.spot, target, years, rate, vol, slope, divs)
        if not 0 <= chance <= 1:
            self.note(f"volatility skew too steep at {_dollars(target)}: odds held between 0 and 1")
        return min(1.0, max(0.0, chance))

    def odds_beyond(self, target: float, at: datetime, flat_vol: float | None = None) -> float | None:
        """Risk-neutral chance the stock is at or beyond `target` at `at`: below it for a target
        under the spot, above it otherwise. None when the target is the spot or `at` is now."""
        if target == self.spot or at <= self.now:
            return None
        below = self.chance_below(target, at, flat_vol)
        return below if target < self.spot else 1 - below

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)


def _view(
    legs: Sequence[Leg],
    entry: _Entry,
    snapshot: MarketSnapshot,
    events: Sequence[Event],
    now: datetime,
    exit_plan: ExitPlan | None,
    *,
    bet: bool = False,
) -> ScenarioView:
    """The view under the snapshot's vol response. A symbol without a current fit carries two
    candidates: the rows shown are the candidate whose worst bad-week column loses more, and the
    bad-week loss (each column) and stress loss are the larger across candidates, apiece, so a
    missing fit never lowers a loss figure."""
    views = [
        _view_under(legs, entry, snapshot, events, now, exit_plan, r, bet=bet)
        for r in responses_for(snapshot)
    ]
    view = max(views, key=lambda v: worst_column(v.bad_week_loss))
    stresses = [v.stress_loss for v in views if v.stress_loss is not None]
    update: dict[str, object] = {
        "bad_week_loss": larger_range([v.bad_week_loss for v in views]),
        "stress_loss": max(stresses, key=lambda st: st.loss) if stresses else None,
    }
    used = snapshot.vol_response
    if used is not None:
        quality = view.data_quality
        update["data_quality"] = quality.model_copy(update={"notes": [*quality.notes, used.note]})
    return view.model_copy(update=update)


def worst_column(r: MoneyRange) -> Decimal:
    return max(r.low, r.mid, r.high)


def larger_range(ranges: Sequence[MoneyRange]) -> MoneyRange:
    """Each volatility column's larger loss across the candidates."""
    return MoneyRange(
        low=max(r.low for r in ranges), mid=max(r.mid for r in ranges), high=max(r.high for r in ranges)
    )


def _view_under(
    legs: Sequence[Leg],
    entry: _Entry,
    snapshot: MarketSnapshot,
    events: Sequence[Event],
    now: datetime,
    exit_plan: ExitPlan | None,
    response: VolResponse,
    *,
    bet: bool = False,
) -> ScenarioView:
    priced_legs = [PricedLeg(leg, price) for leg, price in zip(legs, entry.prices, strict=True)]
    front_day = min(leg.contract.expiry for leg in legs if isinstance(leg, OptionLeg))
    last_day = max(leg.contract.expiry for leg in legs if isinstance(leg, OptionLeg))
    # Dividends owed or received on shares held between two expiries (payoff.py).
    between = sum((d.amount for d in snapshot.dividends if front_day < d.ex_date <= last_day), Decimal(0))
    payoff = analyze(priced_legs, between)
    short_later = any(
        isinstance(leg, OptionLeg) and leg.quantity < 0 and leg.contract.expiry == last_day for leg in legs
    )
    if front_day != last_day and short_later:
        symbol = snapshot.underlying.symbol
        if any(
            e.type is EventType.EARNINGS and e.symbol == symbol and front_day < e.event_date <= last_day
            for e in events
        ):
            raise UnsupportedStructure(
                "a short later leg held through an earnings report after the first expiry (its stress "
                "can't be priced yet)"
            )
    options = [leg for leg in legs if isinstance(leg, OptionLeg)]
    expiry_date = min(o.contract.expiry for o in options)  # the front expiry on two
    later_date = max(o.contract.expiry for o in options) if is_two_expiry(legs) else None
    notes: list[str] = []

    spot = spot_for(snapshot, expiry_date, now)
    if spot.source == "parity":
        age = (now - snapshot.underlying.as_of).total_seconds() / 60
        notes.append(f"spot implied from option prices (stock quote {age:.0f} min old)")
    curve = vol_curve(snapshot, expiry_date, spot.price, now)
    if curve.skipped_wide:
        notes.append(
            f"{curve.skipped_wide} out-of-the-money quotes left out of the volatility curve for wide spreads"
        )
    atm = curve.at(spot.price)
    years = years_between(now, expiry_time(expiry_date))
    forward = forward_price(snapshot, spot.price, expiry_date, now)

    curves = {expiry_date: (curve, atm, years, forward)}
    if later_date is not None:
        later_curve = vol_curve(snapshot, later_date, spot.price, now)
        if later_curve.skipped_wide:
            on = f"{later_date:%b} {later_date.day}"
            notes.append(
                f"{later_curve.skipped_wide} out-of-the-money quotes left out of the {on} "
                "volatility curve for wide spreads"
            )
        curves[later_date] = (
            later_curve,
            later_curve.at(spot.price),
            years_between(now, expiry_time(later_date)),
            forward_price(snapshot, spot.price, later_date, now),
        )

    priced: list[_Leg] = []
    for leg in legs:
        if isinstance(leg, StockLeg):
            priced.append(_Leg(leg, None, 0.0))
            continue
        q = quote_for(snapshot, leg.contract)
        strike = float(leg.contract.strike)
        c, c_atm, c_years, c_forward = curves[leg.contract.expiry]
        priced.append(
            _Leg(leg, q, c.at(strike), skew_factor(strike, c_forward, c_atm, c_years, response.beta))
        )
    book = _Book(priced, snapshot, spot.price)

    mark = _mark(priced, spot)
    model_now = book.model([_Point(spot.price, now, 0.0)])[0]
    anchors = ((book.expiry, float(mark) - model_now),)
    if later_date is not None:
        front_legs = [x for x in priced if x.quote is None or x.quote.contract.expiry == expiry_date]
        front_anchor = (
            float(_mark(front_legs, spot))
            - _Book(front_legs, snapshot, spot.price).model([_Point(spot.price, now, 0.0)])[0]
        )
        anchors = ((book.expiry, front_anchor), (expiry_time(later_date), anchors[0][1] - front_anchor))
    entry_value = package_value(legs, entry.prices)
    today = now.astimezone(NEW_YORK).date()
    days = min(HORIZON_DAYS, trading_days_between(today, expiry_date))
    ends_on = add_trading_days(today, days) if days else today
    exit_levels = _exit_levels(exit_plan)
    ctx = _Ctx(
        legs=list(legs),
        book=book,
        snapshot=snapshot,
        spot=spot.price,
        now=now,
        today=today,
        anchors=anchors,
        base=float(mark) if entry.base_is_mark else float(entry_value),
        curve=curve,
        atm=atm,
        move=implied_move_fraction(atm, days),
        days=days,
        # A same-day position's horizon is today's close (its expiry), not this instant.
        horizon_at=max(now, min(session_close(ends_on), book.expiry)),
        exit_levels=exit_levels,
        notes=notes,
        response=response,
        later_atm=curves[later_date][1] if later_date is not None else 0.0,
        later_years=curves[later_date][2] if later_date is not None else 0.0,
    )

    rows = _grid_rows(ctx)
    if later_date is not None:
        rows.extend(_term_rows(ctx, later_date))
    grid_pnl = [r.pnl for r in rows]
    bad_week = MoneyRange(
        low=_loss(min(p.low for p in grid_pnl)),
        mid=_loss(min(p.mid for p in grid_pnl)),
        high=_loss(min(p.high for p in grid_pnl)),
    )
    impacts, earnings, earnings_event = _events(ctx, events, expiry_date, later_date)
    if earnings is not None and earnings_event is not None:
        rows += _earnings_rows(ctx, earnings_event, earnings)
    stress: StressResult | None = None
    if payoff.max_loss.kind == "unbounded" or loses_to_zero(legs):
        stress_rows = _stress_rows(ctx, earnings_event, earnings)
        rows += stress_rows
        worst = max(stress_rows, key=lambda r: -min(r.pnl.low, r.pnl.mid, r.pnl.high))
        stress = StressResult(loss=_loss(min(worst.pnl.low, worst.pnl.mid, worst.pnl.high)), driver=worst.id)

    strikes = [float(o.contract.strike) for o in options]
    # On two expiries the grid spans the move to the front expiry, where the estimate is drawn.
    reach = implied_move_fraction(atm, trading_days_between(today, expiry_date)) if later_date else ctx.move
    price_grid = _price_grid(spot.price, max(ctx.move, reach), strikes, [float(e.price) for e in exit_levels])
    times: list[tuple[Literal["today", "horizon_end", "expiry"], date, datetime]] = [
        ("today", today, now),
        ("horizon_end", ends_on, ctx.horizon_at),
        ("expiry", expiry_date, book.expiry),
    ]
    curves = [
        Curve(
            label=label,
            on=on,
            pnl=[usd(v - ctx.base) for v in ctx.values([_Point(p, at, 0.0) for p in price_grid])],
        )
        for label, on, at in times
    ]
    outcomes = _expiry_outcomes(ctx, stretches(priced_legs))  # before data quality: it can add a note
    exit_date = _exit_date_view(ctx, exit_plan, expiry_date, price_grid, earnings_event, earnings)
    front = _front_expiry_view(ctx, later_date, price_grid) if later_date is not None else None

    return ScenarioView(
        as_of=snapshot.as_of,
        underlying=snapshot.underlying,
        strategy=strategy_for(legs, payoff.net_premium),
        horizon=Horizon(trading_days=days, ends_on=ends_on),
        implied_move=ImpliedMove(sd_usd=usd(spot.price * ctx.move), sd_fraction=ctx.move),
        events=impacts,
        data_quality=_data_quality(snapshot, priced, spot, now, curve.source, notes),
        max_loss=payoff.max_loss,
        max_gain=payoff.max_gain,
        breakevens=payoff.breakevens,
        net_premium=payoff.net_premium,
        entry_cost=_entry_cost(priced, snapshot),
        margin=None,
        mark=mark,
        liquidation_value=_liquidation_value(priced, snapshot, spot),
        unrealized_pnl=(mark - entry_value) if entry.base_is_mark else None,
        sensitivities=_sensitivities(ctx, model_now),
        rows=rows,
        bad_week_loss=bad_week,
        stress_loss=stress,
        earnings=earnings,
        expiry_outcomes=outcomes,
        price_grid=[usd(s) for s in price_grid],
        curves=curves,
        exit_levels=exit_levels,
        exit_date=exit_date,
        bet=_bet_view(ctx, exit_date, earnings_event, earnings) if bet else None,
        front_expiry=front,
        methodology=METHODOLOGY,
    )


def _bet_view(
    ctx: _Ctx, exit_date: ExitDateView | None, event: Event | None, earnings: EarningsView | None
) -> BetView:
    """What the trade is a bet on, every number a full reprice on the book. The model's values
    are differenced, so the mark anchor cancels."""
    return BetView(
        spot=usd(ctx.spot),
        break_even=_break_even(ctx),
        hold=_hold_effects(ctx, exit_date, event, earnings),
        sides=_sides(ctx),
        atm_vol=ctx.atm,
        leg_vols=[
            LegVol(
                occ_symbol=x.leg.contract.occ_symbol,
                right=x.leg.contract.right,
                strike=x.leg.contract.strike,
                quantity=x.leg.quantity,
                vol=x.vol,
                expiry=x.leg.contract.expiry if ctx.book.later is not None else None,
            )
            for x in ctx.book.legs
            if isinstance(x.leg, OptionLeg)
        ],
    )


def _break_even(ctx: _Ctx) -> BreakEvenMove | None:
    """The daily move m, either way, where f(m) = (V(S(1+m), t1) + V(S(1-m), t1)) / 2 - V(S, now)
    is zero, t1 one trading day on and volatility unchanged: the first sign change on a 0.25%
    grid to 10%, refined on a 0.005% grid inside it and interpolated. f(0) is the trading day's
    time value; its sign says which moves gain. None when a trading day from now is past
    expiry."""
    later = ctx.now + TRADING_DAY
    if later >= ctx.book.expiry:
        return None
    s = ctx.spot

    def f(moves: Sequence[float]) -> list[float]:
        points = [_Point(s * (1 + m), later, 0.0) for m in moves] + [
            _Point(s * (1 - m), later, 0.0) for m in moves
        ]
        v = ctx.book.model([*points, _Point(s, ctx.now, 0.0)])
        n = len(moves)
        return [(v[i] + v[n + i]) / 2 - v[-1] for i in range(n)]

    coarse = [MAX_BREAK_EVEN_MOVE * i / 40 for i in range(41)]
    values = f(coarse)
    day = values[0]
    gains: Literal["smaller", "larger"] | None = "smaller" if day > 0 else "larger" if day < 0 else None
    move: float | None = None
    if gains is not None:
        i = next((i for i in range(1, len(values)) if (values[i] > 0) != (day > 0)), None)
        if i is not None:
            low, high = coarse[i - 1], coarse[i]
            fine = [low + (high - low) * j / 50 for j in range(51)]
            fv = f(fine)
            j = next(j for j in range(1, len(fv)) if (fv[j] > 0) != (day > 0))
            a, b = fv[j - 1], fv[j]
            move = fine[j - 1] + (fine[j] - fine[j - 1]) * a / (a - b)
    return BreakEvenMove(
        daily_move=move,
        annualized=None if move is None else move * math.sqrt(252),
        gains_when=gains,
        per_trading_day=usd(day),
    )


def _hold_effects(
    ctx: _Ctx, exit_date: ExitDateView | None, event: Event | None, earnings: EarningsView | None
) -> HoldEffects:
    """Movement against volatility over the hold: to the plan's time exit, else the scenario
    horizon. Movement is the average of a 1 SD rise and fall at the hold's end, volatility
    unchanged, against no move; volatility is the change the grid pairs with a 1 SD drop
    (VolResponse.down), at no move. Time is no move at the hold's end against now. An earnings
    report before the hold's end is included as the exit-date view includes it: its implied move
    added to the variance, s^2 = (atm + drop)^2 * days/252 + m^2, and every point priced at the
    post-event volatility, so the time number carries the drop."""
    if exit_date is not None:
        days, ends_on = exit_date.trading_days, exit_date.on
        at = min(session_close(ends_on), ctx.book.expiry)
        basis: Literal["time_exit", "horizon"] = "time_exit"
    else:
        days, ends_on, at, basis = (
            ctx.days,
            ctx.horizon_at.astimezone(NEW_YORK).date(),
            ctx.horizon_at,
            "horizon",
        )
    spans = earnings if event is not None and earnings is not None and event_time(event) < at else None
    crush = _crush(ctx, spans) if spans is not None else 0.0
    extra = _later_drop(ctx, spans) if spans is not None else 0.0
    if spans is not None:
        move = math.sqrt((ctx.atm + crush) ** 2 * max(days, 1) / 252 + spans.implied_move**2)
    else:
        move = implied_move_fraction(ctx.atm, days)
    points = 0.0 if at >= ctx.book.expiry else ctx.response.down
    up, down, flat, vol_up, now = ctx.book.model(
        [
            _Point(ctx.target(move), at, crush, extra),
            _Point(ctx.target(-move), at, crush, extra),
            _Point(ctx.spot, at, crush, extra),
            _Point(ctx.spot, at, crush + points, extra),
            _Point(ctx.spot, ctx.now, 0.0),
        ]
    )
    movement, volatility = (up + down) / 2 - flat, vol_up - flat
    return HoldEffects(
        trading_days=days,
        ends_on=ends_on,
        basis=basis,
        move=move,
        movement=usd(movement),
        time=usd(flat - now),
        vol_points=points,
        volatility=usd(volatility),
        driver="movement" if abs(movement) >= abs(volatility) else "volatility",
        earnings_event_id=spans.event_id if spans is not None else None,
        earnings_drop=crush,
    )


def _sides(ctx: _Ctx) -> list[SideLean]:
    """Calls and puts apart, for a trade with a spread on each side (both a long and a short of
    each right): each side's dollars per 1% rise, its legs alone."""
    out: list[SideLean] = []
    for right in (Right.CALL, Right.PUT):
        side = [x for x in ctx.book.legs if isinstance(x.leg, OptionLeg) and x.leg.contract.right is right]
        if not (any(x.leg.quantity > 0 for x in side) and any(x.leg.quantity < 0 for x in side)):
            return []
        book = _Book(side, ctx.snapshot, ctx.spot)
        h = ctx.spot * 0.01
        down, up = book.model([_Point(ctx.spot - h, ctx.now, 0.0), _Point(ctx.spot + h, ctx.now, 0.0)])
        out.append(SideLean(right=right, per_1pct_move=usd((up - down) / 2)))
    return out


def _grid_rows(ctx: _Ctx) -> list[ScenarioRow]:
    rows: list[ScenarioRow] = []
    odds_at = ctx.horizon_at if ctx.horizon_at > ctx.now else ctx.book.expiry
    specs: list[tuple[str, str, float, datetime, VolRange, float | None]] = []
    for k in GRID_SDS:
        spot_move = k * ctx.move
        odds = None if k == 0 else ctx.odds_beyond(ctx.target(spot_move), odds_at)
        stock = f"Stock {_pct(spot_move)} ({k:+d} SD)" if k else "Stock unchanged"
        shift = grid_vol_shift(k, ctx.response)
        for when, at, later in (
            ("instant", ctx.now, "right away"),
            ("horizon", ctx.horizon_at, f"{ctx.days} trading days later"),
        ):
            specs.append((f"grid.{_sd_name(k)}.{when}", f"{stock}, {later}", spot_move, at, shift, odds))
    # Every row's points priced together (one tree per expiry, right and time, not one per row):
    # the same numbers as pricing each row alone.
    values = ctx.values(
        [
            _Point(ctx.target(move), at, s)
            for _, _, move, at, shift, _ in specs
            for s in (shift.low, shift.mid, shift.high)
        ]
    )
    for i, (id_, label, spot_move, at, shift, odds) in enumerate(specs):
        rows.append(
            ctx.row(
                id_, ScenarioKind.GRID, label, spot_move, at, shift, odds, values=values[i * 3 : i * 3 + 3]
            )
        )
    return rows


def _term_rows(ctx: _Ctx, later: date) -> list[ScenarioRow]:
    """Two expiries: the stock unchanged at the horizon's end, the front
    legs' volatility as now and the later legs' down, then up, by the grid's own 2 SD response (half
    and double for low and high, as every row). A calendar's main risk, which a parallel shift hides:
    down hurts a long later leg, up a short one."""
    move = stress_vol_shift(STRESS_SDS, ctx.response)
    at = ctx.horizon_at
    when = "right away" if at <= ctx.now else f"{ctx.days} trading days later"
    front = f"{ctx.book.front:%b} {ctx.book.front.day}"
    shifts = [VolRange(low=s * move.low, mid=s * move.mid, high=s * move.high) for s in (-1, 1)]
    # One batch for both rows: every point is at the same time, so one tree per expiry prices them.
    points = [_Point(ctx.spot, at, 0.0, x) for v in shifts for x in (v.low, v.mid, v.high)]
    values = ctx.values(points)
    rows: list[ScenarioRow] = []
    for i, (sign, way) in enumerate(((-1, "down"), (1, "up"))):
        shift = shifts[i]
        label = (
            f"Stock unchanged, {when}; the {later:%b} {later.day} volatility "
            f"{move.mid * 100:.1f} points {'lower' if sign < 0 else 'higher'}, the {front} unchanged"
        )
        rows.append(
            ctx.row(
                f"term.later_vol_{way}",
                ScenarioKind.TERM,
                label,
                0.0,
                at,
                shift,
                None,
                values=values[3 * i : 3 * i + 3],
            )
        )
    return rows


def _front_expiry_view(ctx: _Ctx, later: date, price_grid: Sequence[float]) -> FrontExpiryView:
    """A two-expiry position at the front expiry's close: front legs at their payoff, later legs
    on the tree at their volatility as now and `points` lower and higher, `points` the grid's own
    2 SD response. Estimates."""
    points = stress_vol_shift(STRESS_SDS, ctx.response).mid
    at = ctx.book.expiry
    grid = list(price_grid)
    pts = [_Point(p, at, 0.0, s) for s in (-points, 0.0, points) for p in grid]
    values = ctx.values(pts)
    n = len(grid)
    low, mid, high = (
        [v - ctx.base for v in values[0:n]],
        [v - ctx.base for v in values[n : 2 * n]],
        [v - ctx.base for v in values[2 * n :]],
    )
    crossings: list[float] = []
    for (a, fa), (b, fb) in pairwise(zip(grid, mid, strict=True)):
        if fa == 0:
            crossings.append(a)
        elif fa * fb < 0:
            crossings.append(a + (b - a) * fa / (fa - fb))
    if mid and mid[-1] == 0:
        crossings.append(grid[-1])
    i = max(range(n), key=lambda j: mid[j])
    return FrontExpiryView(
        on=ctx.book.front,
        later=later,
        vol_points=points,
        low=[usd(v) for v in low],
        mid=[usd(v) for v in mid],
        high=[usd(v) for v in high],
        breakevens=sorted({usd(x) for x in crossings}),
        best=usd(mid[i]),
        best_at=usd(grid[i]),
    )


def _expiry_outcomes(ctx: _Ctx, parts: Sequence[Stretch]) -> list[ExpiryOutcome]:
    """Each stretch's odds of holding the stock at expiry: the chance of ending below its top
    edge minus the chance of ending below its bottom one, from option prices (_Ctx.chance_below).
    A curve whose odds would fall from one edge to the next is arbitrage in the quotes; the odds
    are held flat there, so none goes negative, and the notes say so."""
    if ctx.book.expiry <= ctx.now:
        return []
    outcomes: list[ExpiryOutcome] = []
    below = 0.0
    for part in parts:
        upto = 1.0
        if part.high is not None:
            upto = ctx.chance_below(float(part.high), ctx.book.expiry)
            if upto < below:
                span = f"{_dollars(float(part.low))} and {_dollars(float(part.high))}"
                ctx.note(f"volatility skew too steep between {span}: odds held flat there")
                upto = below
        outcomes.append(ExpiryOutcome(kind=part.kind, low=part.low, high=part.high, odds=upto - below))
        below = upto
    return outcomes


def _events(
    ctx: _Ctx, events: Sequence[Event], expiry: date, later: date | None = None
) -> tuple[list[EventImpact], EarningsView | None, Event | None]:
    """Events in the position's life (to the later expiry on two); the first earnings report
    before the (front) expiry gets an implied move."""
    impacts: list[EventImpact] = []
    earnings: EarningsView | None = None
    earnings_event: Event | None = None
    symbol = ctx.snapshot.underlying.symbol
    for event in sorted(events, key=lambda e: e.event_date):
        if event.symbol not in (None, symbol) or not (ctx.today <= event.event_date <= (later or expiry)):
            continue
        if event.type is EventType.EXPIRY and event.event_date in (expiry, later):
            continue  # the position's own expiries are already stops
        implied: float | None = None
        if (
            event.type is EventType.EARNINGS
            and earnings is None
            and ctx.now < event_time(event) < ctx.book.expiry
        ):
            em = implied_event_move(ctx.snapshot, event, ctx.spot, ctx.now)
            ids = [f"earnings.{name}" for _, name in EARNINGS_MOVES]
            earnings = EarningsView(
                event_id=event.id, implied_move=em.move, post_event_iv=_post_event_iv(ctx, em), row_ids=ids
            )
            earnings_event = event
            implied = em.move
        note = _event_note(event, ctx.legs, implied)
        if later is not None and event.event_date > expiry:
            note += (
                f"; after the {expiry:%b} {expiry.day} legs expire, before the {later:%b} {later.day} legs do"
            )
        impacts.append(EventImpact(event=event, note=note, implied_move=implied))
    return impacts, earnings, earnings_event


def _post_event_iv(ctx: _Ctx, em: EventMove) -> float:
    """Post-event volatility for this position's own expiry, never above its current one.

    The event adds m^2 of variance on top of diffusion to expiry: atm^2 T = post^2 T + m^2, so
    post = sqrt(atm^2 - m^2 / T). On the first expiry after the event that is the term-structure
    sigma_b; on a later expiry the drop is diluted. The straddle method can't see a drop, so the
    volatility stays where it is."""
    if em.method == "straddle":
        return ctx.atm
    years = years_between(ctx.now, ctx.book.expiry)
    return math.sqrt(max(0.0, ctx.atm**2 - em.move**2 / years)) if years > 0 else ctx.atm


def _crush(ctx: _Ctx, earnings: EarningsView) -> float:
    return min(0.0, earnings.post_event_iv - ctx.atm)


def _later_drop(ctx: _Ctx, earnings: EarningsView) -> float:
    """On two expiries, how much more (or less) the later legs' volatility drops after the report
    than the front's (`_crush`): the same event variance spread over the later expiry's longer
    life, post = sqrt(atm_L^2 - m^2 / T_L), so the later drop is the smaller. 0 on one expiry and
    when the event move came from the straddle (no drop is seen there)."""
    crush = _crush(ctx, earnings)
    if ctx.later_years <= 0 or crush == 0:
        return 0.0
    post = math.sqrt(max(0.0, ctx.later_atm**2 - earnings.implied_move**2 / ctx.later_years))
    return min(0.0, post - ctx.later_atm) - crush


EARNINGS_MOVES = ((0, "flat"), (-1, "down_1x"), (1, "up_1x"), (-2, "down_2x"), (2, "up_2x"))


def _earnings_rows(ctx: _Ctx, event: Event, earnings: EarningsView) -> list[ScenarioRow]:
    after = _after_event(event)
    years = years_between(ctx.now, after)
    crush = _crush(ctx, earnings)
    extra = _later_drop(ctx, earnings)
    rows: list[ScenarioRow] = []
    for k, name in EARNINGS_MOVES:
        spot_move = k * earnings.implied_move
        odds = None
        if k and years > 0:  # lognormal with the event move as the whole standard deviation
            odds = ctx.odds_beyond(ctx.target(spot_move), after, earnings.implied_move / math.sqrt(years))
        label = (
            f"Earnings: stock {_pct(spot_move)} ({abs(k)}x the implied move)"
            if k
            else "Earnings: stock unchanged, volatility drops"
        )
        rows.append(
            ctx.row(
                f"earnings.{name}",
                ScenarioKind.EARNINGS,
                label,
                spot_move,
                after,
                VolRange(low=crush, mid=crush, high=crush),
                odds,
                later=(extra, extra, extra),
            )
        )
    return rows


def _stress_rows(ctx: _Ctx, event: Event | None, earnings: EarningsView | None) -> list[ScenarioRow]:
    """Gap-size moves. Volatility follows the grid rule in horizon SDs, except the 2 SD rows,
    which assume volatility rises either way; the earnings row spans no crush to full crush."""
    rows: list[ScenarioRow] = []
    gap = GAP_FLOOR_ETF if ctx.snapshot.underlying.symbol in BROAD_ETFS else GAP_FLOOR_STOCK
    largest = ctx.snapshot.largest_daily_move
    for sign, side in ((-1, "down"), (1, "up")):
        two_sd = sign * STRESS_SDS * ctx.move
        rows.append(
            ctx.row(
                f"stress.{side}_2sd_vol_up",
                ScenarioKind.STRESS,
                f"Stock {_pct(two_sd)} (2 SD), volatility up, {ctx.days} trading days later",
                two_sd,
                ctx.horizon_at,
                stress_vol_shift(STRESS_SDS, ctx.response),
            )
        )
        if largest is not None:
            day = sign * largest
            rows.append(
                ctx.row(
                    f"stress.{side}_largest_day",
                    ScenarioKind.STRESS,
                    f"Stock {_pct(day)} in a day, its largest move in about five years",
                    day,
                    ctx.now,
                    grid_vol_shift(day / ctx.move, ctx.response),
                )
            )
        rows.append(
            ctx.row(
                f"stress.{side}_gap",
                ScenarioKind.STRESS,
                f"Stock gaps {_pct(sign * gap)}",
                sign * gap,
                ctx.now,
                grid_vol_shift(sign * gap / ctx.move, ctx.response),
            )
        )
        if earnings is not None and event is not None:
            crush = _crush(ctx, earnings)
            extra = _later_drop(ctx, earnings)
            big = sign * EARNINGS_STRESS * earnings.implied_move
            rows.append(
                ctx.row(
                    f"stress.{side}_earnings_2_5x",
                    ScenarioKind.STRESS,
                    f"Earnings: stock {_pct(big)} (2.5x the implied move)",
                    big,
                    _after_event(event),
                    VolRange(low=crush, mid=crush / 2, high=0.0),
                    later=(extra, extra / 2, 0.0),
                )
            )
    return rows


def _sensitivities(ctx: _Ctx, model_now: float) -> Sensitivities:
    """Model differences, so the mark anchor cancels: 1% stock move, +1 vol point, one day.
    A dividend going ex within the day takes the stock that much lower (the shares' holder
    gets it in cash), so the day's point sits at the spot less that dividend."""
    h = ctx.spot * 0.01
    tomorrow = min(ctx.now + timedelta(days=1), ctx.book.expiry)
    gone = dividends_going_ex(ctx.snapshot, ctx.now, tomorrow)
    down, up, vol_up, later = ctx.book.model(
        [
            _Point(ctx.spot - h, ctx.now, 0.0),
            _Point(ctx.spot + h, ctx.now, 0.0),
            _Point(ctx.spot, ctx.now, 0.01),
            _Point(ctx.spot - gone, tomorrow, 0.0),
        ]
    )
    shares = sum(x.leg.quantity for x in ctx.book.legs if x.quote is None)
    found = sensitivities_from(model_now, down, up, vol_up, later + shares * gone)
    if ctx.book.later is None:
        return found
    # Two expiries: the later legs' volatility up 1 point alone, so the volatility part can be
    # split between the front and later legs.
    [later_up] = ctx.book.model([_Point(ctx.spot, ctx.now, 0.0, later_shift=0.01)])
    return found.model_copy(update={"per_later_vol_point": usd(later_up - model_now)})


def sensitivities_from(now: float, down: float, up: float, vol_up: float, later: float) -> Sensitivities:
    """Dollar sensitivities from a book's value now and at spot -1%, +1%, +1 vol point and a
    day later. The change in the 1% number after a further 1% rise is the second difference
    up - 2*now + down (dollar gamma for a 1% step)."""
    return Sensitivities(
        per_1pct_move=usd((up - down) / 2),
        per_vol_point=usd(vol_up - now),
        per_day=usd(later - now),
        per_1pct_move_change=usd(up - 2 * now + down),
    )


# --- helpers ---------------------------------------------------------------------------


def _snapshot_for(market: Sequence[MarketSnapshot], symbol: str) -> MarketSnapshot:
    for s in market:
        if s.underlying.symbol == symbol:
            return s
    raise MissingMarketData(f"no market data for {symbol}")


def package_value(legs: Sequence[Leg], prices: Sequence[Decimal]) -> Decimal:
    """Signed dollars: what the legs cost at these per-share prices (negative for a credit)."""
    return sum(
        (Decimal(leg.quantity) * _multiplier(leg) * p for leg, p in zip(legs, prices, strict=True)),
        Decimal(0),
    )


def _multiplier(leg: Leg) -> Decimal:
    return Decimal(1) if isinstance(leg, StockLeg) else Decimal(leg.contract.multiplier)


def trade_entry_prices(trade: TradeSpec, snapshot: MarketSnapshot, now: datetime) -> list[Decimal]:
    """Per-share entry prices of the trade's legs: mids, shifted so the package costs the limit."""
    return _new_trade_entry(trade, snapshot, now).prices


def _new_trade_entry(trade: TradeSpec, snapshot: MarketSnapshot, now: datetime) -> _Entry:
    """Entry prices per leg: mids, with the first option leg adjusted so the package costs the limit."""
    expiry = min(leg.contract.expiry for leg in trade.legs if isinstance(leg, OptionLeg))
    spot = spot_for(snapshot, expiry, now)
    prices: list[Decimal] = []
    for leg in trade.legs:
        if isinstance(leg, StockLeg):
            prices.append(snapshot.underlying.mid or Decimal(str(round(spot.price, 2))))
            continue
        mid = quote_for(snapshot, leg.contract).quote.mid
        if mid is None:
            raise MissingMarketData(f"no two-sided quote for {leg.contract.occ_symbol.strip()}")
        prices.append(mid)
    if trade.limit_price is not None and trade.price_effect is not None:
        _apply_limit(list(trade.legs), prices, trade.limit_price, trade.price_effect)
    return _Entry(prices=prices, base_is_mark=False)


def limit_prices(
    legs: Sequence[Leg], base: Sequence[Decimal], limit: Decimal, effect: Literal["debit", "credit"]
) -> list[Decimal]:
    """Per-share prices from `base`, with one leg shifted so the package costs exactly the limit."""
    prices = list(base)
    _apply_limit(legs, prices, limit, effect)
    return prices


def _apply_limit(
    legs: Sequence[Leg], prices: list[Decimal], limit: Decimal, effect: Literal["debit", "credit"]
) -> None:
    """Shift one leg's price so the package costs exactly the limit, to the cent.

    The limit is net per share of one package: one unit is the gcd of the option contracts and
    the stock in lots of 100, so a 100-share buy-write at 95 costs $9,500. Every leg's size is
    a whole number of units, r = |qty| x multiplier / (100 x units), and the difference from
    the mids is a whole number of cents per unit, so it divides exactly onto a leg whose r has
    no prime factors but 2 and 5. Without such a leg the limit can't be placed to the cent."""
    target = limit_cost(legs, limit, effect)
    sizes = [abs(leg.quantity) * int(_multiplier(leg)) for leg in legs]
    units = reduce(math.gcd, (size // 100 for size in sizes))
    at_mid = package_value(legs, prices)
    ratios = [size // (100 * units) for size in sizes]
    exact = [i for i, r in enumerate(ratios) if _terminates(r)]
    if not exact:
        raise UnsupportedStructure(f"a limit price can't be split to the cent over legs {ratios}")
    i = min(exact, key=lambda j: ratios[j])
    prices[i] += (target - at_mid) / (Decimal(legs[i].quantity) * _multiplier(legs[i]))


def limit_cost(legs: Sequence[Leg], limit: Decimal, effect: Literal["debit", "credit"]) -> Decimal:
    """Signed dollars a package costs at its net limit (negative for a credit): the limit is per
    share of one unit, the gcd of the option contracts and the stock in lots of 100."""
    sizes = [abs(leg.quantity) * int(_multiplier(leg)) for leg in legs]
    if any(size % 100 for size in sizes):
        raise UnsupportedStructure("a limit-priced package needs stock in lots of 100 shares")
    units = reduce(math.gcd, (size // 100 for size in sizes))
    return (1 if effect == "debit" else -1) * limit * 100 * units


def _terminates(n: int) -> bool:
    """1/n is a finite decimal."""
    for p in (2, 5):
        while n % p == 0:
            n //= p
    return n == 1


def _mark(priced: Sequence[_Leg], spot: Spot) -> Decimal:
    total = Decimal(0)
    for x in priced:
        if x.quote is None:
            total += Decimal(x.leg.quantity) * Decimal(str(round(spot.price, 4)))
            continue
        mid = x.quote.quote.mid
        if mid is None:
            raise MissingMarketData(f"no two-sided quote to mark {x.quote.contract.occ_symbol.strip()}")
        total += Decimal(x.leg.quantity) * Decimal(x.quote.contract.multiplier) * mid
    return cents(total)


def _liquidation_value(priced: Sequence[_Leg], snapshot: MarketSnapshot, spot: Spot) -> Decimal:
    """Close every leg now: sell longs at the bid, buy shorts back at the ask.

    A long with no bid is worth nothing to sell. A short with no ask can't be priced to close;
    that is refused rather than guessed."""
    total = Decimal(0)
    stock = snapshot.underlying
    for x in priced:
        long = x.leg.quantity > 0
        if x.quote is None:
            side = stock.bid if long else stock.ask
            price = side if side is not None else Decimal(str(round(spot.price, 2)))
            total += Decimal(x.leg.quantity) * price
            continue
        side = x.quote.quote.bid if long else x.quote.quote.ask
        if side is None:
            if long:
                side = Decimal(0)
            else:
                raise MissingMarketData(f"no ask to buy back {x.quote.contract.occ_symbol.strip()}")
        total += Decimal(x.leg.quantity) * Decimal(x.quote.contract.multiplier) * side
    return cents(total)


def _entry_cost(priced: Sequence[_Leg], snapshot: MarketSnapshot) -> Decimal:
    """Half the spread to get in and half to get out: the full bid-ask spread on every leg."""
    total = Decimal(0)
    for x in priced:
        q = snapshot.underlying if x.quote is None else x.quote.quote
        if q.bid is None or q.ask is None:
            continue
        total += abs(Decimal(x.leg.quantity)) * _multiplier(x.leg) * (q.ask - q.bid)
    return cents(total)


def _data_quality(
    snapshot: MarketSnapshot,
    priced: Sequence[_Leg],
    spot: Spot,
    now: datetime,
    iv_source: Literal["solved", "vendor"],
    notes: list[str],
) -> DataQuality:
    quotes = [x.quote.quote for x in priced if x.quote is not None]
    if spot.source == "quote" or any(isinstance(x.leg, StockLeg) for x in priced):
        quotes.append(snapshot.underlying)
    ages = [(now - q.as_of).total_seconds() for q in quotes]
    spreads = [
        float((q.ask - q.bid) / q.mid) for q in quotes if q.bid is not None and q.ask is not None and q.mid
    ]
    return DataQuality(
        quote_age_seconds=max(ages, default=0.0),
        widest_spread_fraction=max(spreads, default=0.0),
        iv_source=iv_source,
        notes=notes,
    )


def _exit_date_view(
    ctx: _Ctx,
    plan: ExitPlan | None,
    expiry: date,
    price_grid: Sequence[float],
    event: Event | None,
    earnings: EarningsView | None,
) -> ExitDateView | None:
    """The grid at the close of the exit plan's time exit day (its first time rule). None with no
    time rule or once the day is today or past.

    Moves are lognormal, spot * exp(k * s - s^2 / 2), s the log SD to that day, so a far exit
    can't go below zero; s is the at-the-money vol over the trading days to it. An earnings report before
    the day adds its implied move: s^2 = post^2 * days/252 + m^2, and every leg is priced at the
    post-event volatility (the earnings rows' drop), the grid's response coming on top. Odds
    follow the same s. On expiry day the values are the payoff, exactly."""
    rules = plan.rules if plan is not None else []
    timed = next((r.trigger for r in rules if isinstance(r.trigger, DaysBeforeExpiryTrigger)), None)
    if timed is None:
        return None
    day = trading_days_before(expiry, timed.days)
    if day <= ctx.today:
        return None
    days = trading_days_between(ctx.today, day)
    at = min(session_close(day), ctx.book.expiry)
    spans = earnings if event is not None and earnings is not None and event_time(event) < at else None
    crush = _crush(ctx, spans) if spans is not None else 0.0
    extra = _later_drop(ctx, spans) if spans is not None else 0.0
    event_move = spans.implied_move if spans is not None else 0.0
    log_sd = math.sqrt((ctx.atm + crush) ** 2 * max(days, 1) / 252 + event_move**2)
    years = years_between(ctx.now, at)
    flat = log_sd / math.sqrt(years) if spans is not None and years > 0 else None

    # Centered on the lognormal median, as the odds are; no move stays the stock unchanged.
    moves = [math.exp(k * log_sd - log_sd**2 / 2) - 1 if k else 0.0 for k in GRID_SDS]
    shifts = [grid_vol_shift(k, ctx.response) for k in GRID_SDS]
    points = [
        _Point(ctx.target(m), at, s + crush, extra)
        for m, v in zip(moves, shifts, strict=True)
        for s in (v.low, v.mid, v.high)
    ]
    points += [_Point(p, at, crush, extra) for p in price_grid]
    values = ctx.values(points)  # one batch: every row and the curve share the valuation time
    rows: list[ScenarioRow] = []
    for i, (k, spot_move, shift) in enumerate(zip(GRID_SDS, moves, shifts, strict=True)):
        odds = None if k == 0 else ctx.odds_beyond(ctx.target(spot_move), at, flat)
        stock = f"Stock {_pct(spot_move)} ({k:+d} SD)" if k else "Stock unchanged"
        label = f"{stock}, on {day:%b} {day.day}"
        vols = VolRange(low=shift.low + crush, mid=shift.mid + crush, high=shift.high + crush)
        row_values = values[3 * i : 3 * i + 3]
        rows.append(
            ctx.row(f"exit.{_sd_name(k)}", ScenarioKind.GRID, label, spot_move, at, vols, odds, row_values)
        )
    pnl = [v for r in rows for v in (r.pnl.low, r.pnl.mid, r.pnl.high)]
    curve = [usd(v - ctx.base) for v in values[3 * len(GRID_SDS) :]]
    return ExitDateView(
        on=day,
        trading_days=days,
        implied_move=ImpliedMove(sd_usd=usd(ctx.spot * log_sd), sd_fraction=log_sd),
        rows=rows,
        worst=min(pnl),
        best=max(pnl),
        curve=Curve(label="exit_date", on=day, pnl=curve),
        earnings_event_id=spans.event_id if spans is not None else None,
    )


def _exit_levels(plan: ExitPlan | None) -> list[ExitLevel]:
    if plan is None:
        return []
    return [
        ExitLevel(kind=r.kind, price=r.trigger.level)
        for r in plan.rules
        if isinstance(r.trigger, UnderlyingPriceTrigger)
    ]


def _flags(
    ctx: _Ctx, target: float, at: datetime, spot_move: float, kind: ScenarioKind
) -> list[ScenarioFlag]:
    flags: list[ScenarioFlag] = []
    shorts_itm = [
        leg for leg in ctx.legs if isinstance(leg, OptionLeg) and leg.quantity < 0 and _itm(leg, target)
    ]
    if shorts_itm:
        flags.append(ScenarioFlag.SHORT_LEG_ITM)
    calls = [leg for leg in shorts_itm if leg.contract.right is Right.CALL]
    if calls:
        # An ex-date before the row's time (within a week for instant rows) invites early assignment.
        until = min(max(at, ctx.now + timedelta(days=7)), expiry_time(calls[0].contract.expiry))
        if cash_dividends(ctx.snapshot, ctx.now, until):
            flags.append(ScenarioFlag.ASSIGNMENT_RISK_EX_DIV)
    if (at == ctx.now or kind is not ScenarioKind.GRID) and spot_move != 0:
        lo, hi = sorted((ctx.spot, target))
        if any(lo < float(e.price) < hi for e in ctx.exit_levels):
            flags.append(ScenarioFlag.GAP_PAST_STOP)
    return flags


def _itm(leg: OptionLeg, spot: float) -> bool:
    strike = float(leg.contract.strike)
    return spot > strike if leg.contract.right is Right.CALL else spot < strike


def _after_event(event: Event) -> datetime:
    """Just after the report: the next open for an after-close report, else that day's close."""
    if event.session == "before_open":
        return session_close(event.event_date)
    next_day = add_trading_days(event.event_date, 1)
    return datetime.combine(next_day, datetime.min.time(), tzinfo=NEW_YORK).replace(hour=9, minute=30)


def _event_note(event: Event, legs: Sequence[Leg], implied: float | None) -> str:
    when = event.event_date.strftime("%b %d").replace(" 0", " ")
    est = "" if event.status == "confirmed" else " (estimated)"
    if event.type is EventType.EARNINGS:
        if implied is None:
            return f"Earnings {when}{est}"
        return f"Earnings {when}{est}: the market expects a move of about {implied:.1%}"
    if event.type is EventType.EX_DIVIDEND:
        short_calls = any(
            isinstance(leg, OptionLeg) and leg.quantity < 0 and leg.contract.right is Right.CALL
            for leg in legs
        )
        extra = "; short calls in the money may be assigned early the day before" if short_calls else ""
        return f"Ex-dividend {when}{est}{extra}"
    if event.type is EventType.HOLDING_EARNINGS and event.holding is not None:
        h = event.holding
        return f"{h.symbol} earnings {when}{est}: {h.symbol} is {h.weight:.1%} of {event.symbol}"
    if event.type is EventType.EXPIRY:
        return f"Monthly options expiration {when}"
    return f"{event.type.value.replace('_', ' ').capitalize()} {when}{est}"


def _price_grid(spot: float, move: float, strikes: Sequence[float], levels: Sequence[float]) -> list[float]:
    lo, hi = max(spot * (1 - 3 * move), 0.01), spot * (1 + 3 * move)
    lo, hi = min([lo, *levels]), max([hi, *levels])
    points = {round(float(x), 2) for x in np.linspace(lo, hi, GRID_POINTS)}
    points |= {round(k, 2) for k in [*strikes, *levels] if lo <= k <= hi}
    return sorted(p for p in points if p > 0)


def _sd_name(k: int) -> str:
    return "flat" if k == 0 else f"{'down' if k < 0 else 'up'}_{abs(k)}sd"


def _dollars(price: float) -> str:
    return f"${price:,.2f}"


def _pct(fraction: float) -> str:
    return f"{fraction * 100:+.1f}%"


def _range(values: Sequence[float]) -> MoneyRange:
    low, mid, high = values
    return MoneyRange(low=usd(low), mid=usd(mid), high=usd(high))


def _loss(pnl: Decimal) -> Decimal:
    return max(Decimal(0), -pnl)
