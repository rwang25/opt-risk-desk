"""Account roll-up: bad-week and stress loss per underlying and for the account.

Netting: every leg held on one underlying, across positions and
expiries, is repriced at the same scenario points (same stock move, same volatility shift,
same day) and the P&L is added before taking the worst point. That netting is exact: it is
the same stock. Across underlyings the losses are added with no diversification credit,
which assumes every name has its bad week at once.

The book's scenarios follow the per-position grid (scenarios.py):
- Horizon: 5 trading days for every leg. A leg that expires sooner is held at its intrinsic
  value at the scenario's stock price from its expiry on.
- Moves: -2..+2 standard deviations of the implied move, using the at-the-money volatility of
  the first held expiry on or after the horizon end (else the last one). A book with no options
  takes the first quoted chain the same way, else one-year realized volatility from daily
  closes, noted as such.
- Values: each option leg is its mid-quote mark plus the model's change from now, so the
  no-move point is exactly the mark.
- Stress, only when the book loses without limit above its top strike or keeps losing to a
  stock price of zero: +/-2 SD with volatility up at the horizon end, and right away the
  largest one-day move in about five years and the gap floor. The 2.5x earnings row stays a
  per-trade row: the account roll-up has no earnings scenario.
Losses are positive dollars; a book that gains everywhere has a loss of 0.

Exposure: the netted book repriced right away at the stock
1% down and up, every strike's volatility up 1 point, and one calendar day later, the same
reprices the scenario view makes for one position (scenarios._sensitivities). A leg that
expires within the day is held at intrinsic value. Across underlyings the numbers are added,
as if every name moved 1% at once. Each book uses its own spot (the parity spot of its
reference expiry), so a trade that changes the reference expiry moves the spot by cents.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from decimal import Decimal

import numpy as np

from opt_risk_desk.calendar import NEW_YORK, add_trading_days, session_close
from opt_risk_desk.market import (
    MissingMarketData,
    VolCurve,
    cash_dividends,
    dividends_going_ex,
    expiry_time,
    forward_price,
    quote_for,
    right_of,
    spot_for,
    vol_curve,
    years_between,
)
from opt_risk_desk.models import (
    Leg,
    MarketSnapshot,
    MoneyRange,
    OptionLeg,
    Right,
    Sensitivities,
    StockLeg,
    VolRange,
    VolResponse,
)
from opt_risk_desk.money import usd
from opt_risk_desk.payoff import loses_to_zero, unbounded_above
from opt_risk_desk.pricing import FloatArray, american_price, american_prices_side_by_side
from opt_risk_desk.rates import snapshot_rate
from opt_risk_desk.scenarios import (
    BROAD_ETFS,
    GAP_FLOOR_ETF,
    GAP_FLOOR_STOCK,
    GRID_SDS,
    HORIZON_DAYS,
    STRESS_SDS,
    larger_range,
    sensitivities_from,
    worst_column,
)
from opt_risk_desk.vol import (
    grid_vol_shift,
    implied_move_fraction,
    responses_for,
    shifted,
    skew_factor,
    stress_vol_shift,
)


@dataclass(frozen=True)
class BookRisk:
    """One underlying's book: worst losses under the low, mid and high volatility columns."""

    symbol: str
    bad_week: MoneyRange
    stress: Decimal | None  # None when the book has neither unlimited nor stock-to-zero risk
    mark: Decimal
    move: float  # one standard deviation over the horizon, as a fraction
    move_source: str  # "implied" or "realized"
    exposure: Sensitivities | None = None  # None unless asked for (book_risk(exposure=True))

    @property
    def worst_bad_week(self) -> Decimal:
        return max(self.bad_week.low, self.bad_week.mid, self.bad_week.high)


@dataclass(frozen=True)
class AccountRisk:
    books: dict[str, BookRisk]

    @property
    def bad_week(self) -> Decimal:
        return sum((b.worst_bad_week for b in self.books.values()), Decimal(0))

    @property
    def stress(self) -> Decimal | None:
        losses = [b.stress for b in self.books.values() if b.stress is not None]
        return sum(losses, Decimal(0)) if losses else None

    @property
    def exposure(self) -> Sensitivities:
        """Every book's exposure added, as if all underlyings moved 1% together."""
        found = [b.exposure for b in self.books.values() if b.exposure is not None]
        return Sensitivities(
            per_1pct_move=sum((e.per_1pct_move for e in found), Decimal(0)),
            per_vol_point=sum((e.per_vol_point for e in found), Decimal(0)),
            per_day=sum((e.per_day for e in found), Decimal(0)),
            per_1pct_move_change=sum((e.per_1pct_move_change for e in found), Decimal(0)),
        )


@dataclass(frozen=True)
class _Point:
    spot: float
    at: datetime
    shift: float


@dataclass(frozen=True)
class _Priced:
    leg: Leg
    vol: float  # 0 for stock
    mark: float  # dollars, signed by quantity
    model_now: float
    skew: float = 1.0  # how much more than at the money this strike's volatility rises (vol.py)


def account_risk(legs: Sequence[Leg], market: Sequence[MarketSnapshot], now: datetime) -> AccountRisk:
    """Group legs by underlying and roll each book up; every underlying needs a snapshot."""
    by_symbol: dict[str, list[Leg]] = defaultdict(list)
    for leg in legs:
        by_symbol[_underlying(leg)].append(leg)
    snapshots = {s.underlying.symbol: s for s in market}
    books: dict[str, BookRisk] = {}
    for symbol, book_legs in sorted(by_symbol.items()):
        if symbol not in snapshots:
            raise MissingMarketData(f"no market data for {symbol}")
        books[symbol] = book_risk(book_legs, snapshots[symbol], now, exposure=True)
    return AccountRisk(books)


def book_risk(
    legs: Sequence[Leg], snapshot: MarketSnapshot, now: datetime, exposure: bool = False
) -> BookRisk:
    """The book's bad-week and stress loss under the snapshot's vol response. A symbol without a
    current fit carries two candidates: each is priced and the larger loss counts, apiece (each
    bad-week column and the stress loss), as in scenarios._view. With `exposure`, also the
    book's dollar exposure; it doesn't depend on the response (no point moves down with a vol
    rise), so only the first candidate prices it."""
    books = [
        _book_risk(legs, snapshot, now, r, exposure and i == 0) for i, r in enumerate(responses_for(snapshot))
    ]
    worst = max(books, key=lambda b: worst_column(b.bad_week))
    stresses = [b.stress for b in books if b.stress is not None]
    return replace(
        worst,
        bad_week=larger_range([b.bad_week for b in books]),
        stress=max(stresses) if stresses else None,
        exposure=books[0].exposure,
    )


def _book_risk(
    legs: Sequence[Leg], snapshot: MarketSnapshot, now: datetime, response: VolResponse, exposure: bool
) -> BookRisk:
    symbol = snapshot.underlying.symbol
    today = now.astimezone(NEW_YORK).date()
    horizon_end = add_trading_days(today, HORIZON_DAYS)
    horizon_at = session_close(horizon_end)
    expiries = sorted({leg.contract.expiry for leg in legs if isinstance(leg, OptionLeg)})
    live = [e for e in expiries if expiry_time(e) > now]
    # A book of shares alone takes its move from whatever chain is quoted, like the book after a trade.
    candidates = live or sorted(
        {q.contract.expiry for q in snapshot.options if expiry_time(q.contract.expiry) > now}
    )
    ref = next((e for e in candidates if e >= horizon_end), candidates[-1] if candidates else None)

    curves: dict[date, VolCurve] = {}
    if ref is not None:
        spot = spot_for(snapshot, ref, now).price
        for e in {*live, ref}:
            curves[e] = vol_curve(snapshot, e, spot, now)
        move = implied_move_fraction(curves[ref].at(spot), HORIZON_DAYS)
        move_source = "implied"
    else:
        mid = snapshot.underlying.mid
        if mid is None:
            raise MissingMarketData(f"no two-sided quote for {symbol}")
        spot = float(mid)
        if snapshot.realized_vol is None:
            raise MissingMarketData(f"no volatility for {symbol}: no options held and no price history")
        move = implied_move_fraction(snapshot.realized_vol, HORIZON_DAYS)
        move_source = "realized"

    priced = [_price(leg, snapshot, curves, spot, now, response.beta) for leg in legs]
    mark = sum(p.mark for p in priced)

    def worst(scenarios: Sequence[tuple[float, datetime, VolRange]]) -> MoneyRange:
        points = [
            _Point(max(spot * (1 + m), 0.01), at, s)
            for m, at, shift in scenarios
            for s in (shift.low, shift.mid, shift.high)
        ]
        pnl = [v - mark for v in _values(priced, snapshot, points, spot)]
        low, mid_, high = (_loss(min(pnl[i::3])) for i in range(3))
        return MoneyRange(low=low, mid=mid_, high=high)

    grid = [
        (k * move, at, grid_vol_shift(k, response)) for k in GRID_SDS for at in (now, max(now, horizon_at))
    ]
    bad_week = worst(grid)

    stress: Decimal | None = None
    if unbounded_above(legs) or loses_to_zero(legs):
        gap = GAP_FLOOR_ETF if symbol in BROAD_ETFS else GAP_FLOOR_STOCK
        rows: list[tuple[float, datetime, VolRange]] = []
        for sign in (-1, 1):
            rows.append(
                (sign * STRESS_SDS * move, max(now, horizon_at), stress_vol_shift(STRESS_SDS, response))
            )
            rows.append((sign * gap, now, grid_vol_shift(sign * gap / move, response)))
            if snapshot.largest_daily_move is not None:
                day = sign * snapshot.largest_daily_move
                rows.append((day, now, grid_vol_shift(day / move, response)))
        s = worst(rows)
        stress = max(s.low, s.mid, s.high)

    return BookRisk(
        symbol=symbol,
        bad_week=bad_week,
        stress=stress,
        mark=usd(mark),
        move=move,
        move_source=move_source,
        exposure=_exposure(priced, snapshot, spot, now) if exposure else None,
    )


def _exposure(
    priced: Sequence[_Priced], snapshot: MarketSnapshot, spot: float, now: datetime
) -> Sensitivities:
    """Dollar change in the book's value: 1% stock move, +1 vol point, one day, and how much the
    1% number grows after a further 1% rise. The value right away at the spot is the mark, so
    differences against it are model differences. A dividend going ex within the day, or by an
    option's earlier expiry, takes the stock that much lower for that option; shares keep their
    value at the spot (the holder gets the dividend in cash), as in the scenario view."""
    h = spot * 0.01
    later_at = now + timedelta(days=1)
    down, up, vol_up = _values(
        priced,
        snapshot,
        [_Point(spot - h, now, 0.0), _Point(spot + h, now, 0.0), _Point(spot, now, 0.01)],
        spot,
    )
    by_drop: dict[float, list[_Priced]] = defaultdict(list)
    for p in priced:
        leg = p.leg
        until = later_at if isinstance(leg, StockLeg) else min(later_at, expiry_time(leg.contract.expiry))
        by_drop[0.0 if isinstance(leg, StockLeg) else dividends_going_ex(snapshot, now, until)].append(p)
    later = sum(
        _values(group, snapshot, [_Point(spot - drop, later_at, 0.0)], spot)[0]
        for drop, group in by_drop.items()
    )
    return sensitivities_from(sum(p.mark for p in priced), down, up, vol_up, later)


def _price(
    leg: Leg, snapshot: MarketSnapshot, curves: dict[date, VolCurve], spot: float, now: datetime, beta: float
) -> _Priced:
    if isinstance(leg, StockLeg):
        value = leg.quantity * spot
        return _Priced(leg, 0.0, value, value)
    c = leg.contract
    if expiry_time(c.expiry) <= now:
        value = leg.quantity * c.multiplier * float(_intrinsic(leg, spot))
        return _Priced(leg, 0.0, value, value)
    q = quote_for(snapshot, c)
    if q.quote.mid is None:
        raise MissingMarketData(f"no two-sided quote to mark {c.occ_symbol.strip()}")
    curve = curves[c.expiry]
    vol = curve.at(float(c.strike))
    mark = leg.quantity * c.multiplier * float(q.quote.mid)
    model = leg.quantity * c.multiplier * float(_model(leg, snapshot, spot, now, vol)[0])
    years = years_between(now, expiry_time(c.expiry))
    forward = forward_price(snapshot, spot, c.expiry, now)
    skew = skew_factor(float(c.strike), forward, curve.at(spot), years, beta)
    return _Priced(leg, vol, mark, model, skew)


def _values(
    priced: Sequence[_Priced], snapshot: MarketSnapshot, points: Sequence[_Point], spot: float
) -> list[float]:
    """Book value at each point, one tree per leg and valuation time; points below `spot` are
    down moves."""
    out = np.zeros(len(points))
    by_time: dict[datetime, list[int]] = defaultdict(list)
    for i, pt in enumerate(points):
        by_time[pt.at].append(i)
    for at, idx in by_time.items():
        spots = np.array([points[i].spot for i in idx])
        shifts = np.array([points[i].shift for i in idx])
        models = _models(priced, snapshot, spots, at, shifts, spot)
        for p in priced:
            leg = p.leg
            if isinstance(leg, StockLeg):
                out[idx] += leg.quantity * spots
                continue
            c = leg.contract
            units = leg.quantity * c.multiplier
            if at >= expiry_time(c.expiry):
                out[idx] += units * _intrinsic(leg, spots)
                continue
            model = units * models[id(p)]
            out[idx] += p.mark + model - p.model_now
    return [float(v) for v in out]


def _models(
    priced: Sequence[_Priced],
    snapshot: MarketSnapshot,
    spots: FloatArray,
    at: datetime,
    shifts: FloatArray,
    spot: float,
) -> dict[int, FloatArray]:
    """Each live option leg's model value per share at these points (by `id` of its `_Priced`):
    legs on one expiry and right priced in one tree (pricing.american_prices_side_by_side), each
    what `_model` gives that leg alone, bit for bit."""
    groups: dict[tuple[date, Right], list[tuple[_Priced, OptionLeg]]] = defaultdict(list)
    for p in priced:
        leg = p.leg
        if isinstance(leg, OptionLeg) and at < expiry_time(leg.contract.expiry):
            groups[(leg.contract.expiry, leg.contract.right)].append((p, leg))
    out: dict[int, FloatArray] = {}
    down = spots < spot
    for group in groups.values():
        c = group[0][1].contract
        end = expiry_time(c.expiry)
        years = years_between(at, end)
        values = american_prices_side_by_side(
            spots,
            [float(leg.contract.strike) for _, leg in group],
            [shifted(p.vol, shifts, p.skew, down) for p, _ in group],
            years,
            snapshot_rate(snapshot, years),
            right_of(c),
            cash_dividends(snapshot, at, end),
        )
        for (p, _), v in zip(group, values, strict=True):
            out[id(p)] = v
    return out


def _model(
    leg: OptionLeg,
    snapshot: MarketSnapshot,
    spot: FloatArray | float,
    at: datetime,
    vol: FloatArray | float,
) -> FloatArray:
    c = leg.contract
    end = expiry_time(c.expiry)
    years = years_between(at, end)
    return american_price(
        spot,
        float(c.strike),
        years,
        snapshot_rate(snapshot, years),
        vol,
        right_of(c),
        cash_dividends(snapshot, at, end),
    )


def _intrinsic[T: (float, FloatArray)](leg: OptionLeg, spot: T) -> T:
    k = float(leg.contract.strike)
    if leg.contract.right is Right.CALL:
        return np.maximum(spot - k, 0.0)  # pyright: ignore[reportReturnType]
    return np.maximum(k - spot, 0.0)  # pyright: ignore[reportReturnType]


def _underlying(leg: Leg) -> str:
    return leg.symbol if isinstance(leg, StockLeg) else leg.contract.underlying


def _loss(pnl: float) -> Decimal:
    return max(Decimal(0), usd(-pnl))
