"""Pricing inputs from a MarketSnapshot: spot, volatility, dividends and time.

Vendor-neutral on purpose: everything here works from the MarketSnapshot model, so a new
data vendor only has to fill the snapshot. Nothing here guesses: a leg that can't be
priced raises MissingMarketData with plain words, and the caller decides what to do.

Spot. Free stock quotes can be 15 minutes behind the option quotes (a delayed feed),
and pricing options off a stale spot puts every mark off. When the stock quote is missing
or more than a minute apart from the option quotes (in either direction), spot comes from
put-call parity on the at-the-money
strikes of the position's expiry, the median over the seven strikes nearest the forward.
European parity, S = C - P + K e^(-rT) + PV(dividends), is only the first guess: an American
put is worth more than its European twin by its early-exercise premium (about $0.24 at the
money on SPY in October 2026, 36 days out, 4% rates), which would leave the spot that much
low and every in-the-money mark off by it. So each strike's spot is refined until the
American call minus put, priced on one volatility (the call's), matches C - P. Seven strikes
rather than three because single pairs on a free feed scatter by about $0.25.
"""

import math
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from itertools import pairwise
from statistics import median
from typing import Literal

import numpy as np

from opt_risk_desk.calendar import NEW_YORK, previous_trading_day, session_close
from opt_risk_desk.models import MarketSnapshot, OptionContract, OptionQuote, Right
from opt_risk_desk.pricing import CashDividend, american_price, implied_vols
from opt_risk_desk.rates import snapshot_rate

STALE_STOCK_SECONDS = 60
# Out-of-the-money quotes wider than this share of their mid are left out of the vol curve, so
# one noisy strike can't kink it.
WIDE_SPREAD_FRACTION = 0.5
# The volatility curve's slope is a central difference this share of the strike either side:
# narrower than any listed strike spacing, so it reads the curve's own segments.
SLOPE_STEP = 1e-4
_YEAR_SECONDS = 365 * 24 * 3600
_PARITY_STRIKES = 7
_PARITY_ROUNDS = 3


class MissingMarketData(ValueError):
    """A number the pricing needs can't be computed from the quotes; refuse, don't guess."""


@dataclass(frozen=True)
class Spot:
    price: float
    source: Literal["quote", "parity"]


def years_between(start: datetime, end: datetime) -> float:
    return max(0.0, (end - start).total_seconds() / _YEAR_SECONDS)


def expiry_time(expiry: date) -> datetime:
    """Options stop trading at the close on expiry day."""
    return session_close(expiry)


def right_of(contract: OptionContract) -> Literal["call", "put"]:
    return "call" if contract.right is Right.CALL else "put"


def cash_dividends(snapshot: MarketSnapshot, valuation: datetime, until: datetime) -> list[CashDividend]:
    """Dividends going ex after `valuation` and by `until`.

    The stock drops at the ex-date's open, but an exercise captures the dividend only if made
    by the close of the trading day before (it settles into stock the next morning), so that
    close is the deadline. Between it and the open, the dividend comes off the spot but no
    exercise can capture it."""
    out: list[CashDividend] = []
    for d in snapshot.dividends:
        ex = datetime.combine(d.ex_date, time(9, 30), tzinfo=NEW_YORK)
        if valuation < ex <= until:
            deadline = session_close(previous_trading_day(d.ex_date))
            out.append(
                CashDividend(
                    years=years_between(valuation, ex),
                    amount=float(d.amount),
                    exercise_by=_signed_years(valuation, deadline),
                )
            )
    return out


def dividends_going_ex(snapshot: MarketSnapshot, start: datetime, end: datetime) -> float:
    """Per share: the cash dividends going ex after `start` and by `end`, the amount the stock
    opens lower by while a holder of the shares receives it in cash."""
    return sum((d.amount for d in cash_dividends(snapshot, start, end)), 0.0)


def _signed_years(start: datetime, end: datetime) -> float:
    return years_between(start, end) if end >= start else -years_between(end, start)


def chain(snapshot: MarketSnapshot, expiry: date) -> list[OptionQuote]:
    return [q for q in snapshot.options if q.contract.expiry == expiry and not q.contract.adjusted]


def quote_for(snapshot: MarketSnapshot, contract: OptionContract) -> OptionQuote:
    for q in snapshot.options:
        if q.contract.occ_symbol == contract.occ_symbol:
            return q
    raise MissingMarketData(f"no quote for {contract.occ_symbol.strip()}")


def spot_for(snapshot: MarketSnapshot, expiry: date, now: datetime) -> Spot:
    stock = snapshot.underlying
    options = chain(snapshot, expiry)
    newest_option = max((q.quote.as_of for q in options), default=None)
    # Out of step either way: a delayed stock quote, or a live one beside old option quotes.
    stale = stock.mid is None or (
        newest_option is not None and abs((newest_option - stock.as_of).total_seconds()) > STALE_STOCK_SECONDS
    )
    if stale:
        parity = _parity_spot(snapshot, options, expiry, now)
        if parity is not None:
            return Spot(parity, "parity")
    if stock.mid is None:
        raise MissingMarketData(f"no two-sided quote for {stock.symbol} and no option pair to imply it")
    return Spot(float(stock.mid), "quote")


@dataclass(frozen=True)
class VolCurve:
    """(strike, IV) for one expiry, ascending, and where the IVs came from."""

    points: list[tuple[float, float]]
    source: Literal["solved", "vendor"]
    skipped_wide: int = 0  # out-of-the-money quotes left out for a wide spread

    def at(self, strike: float) -> float:
        return vol_at(self.points, strike)

    def slope(self, strike: float) -> float:
        """dIV/dK. Between known points it is the segment's slope; at a known point, the average
        of the two sides; beyond the ends, where the curve is flat, zero."""
        h = strike * SLOPE_STEP
        return (self.at(strike + h) - self.at(strike - h)) / (2 * h)


# Work kept for one calculation (`solving_once`): pure results, by kind ("vol" for
# `vol_curve`, "units" for scenarios' leg values). The vol solve reads only the snapshot's
# option quotes, rates and dividends, so a copy of a snapshot that shares those objects (a
# `model_copy` adding the vol response) shares its solves. Each entry holds the objects whose
# ids are in its key, so those ids can't be reused by others while it's kept.
_kept: ContextVar[dict[str, dict[tuple[object, ...], tuple[tuple[object, ...], object]]] | None] = ContextVar(
    "opt_risk_desk_kept", default=None
)


@contextmanager
def solving_once() -> Generator[None]:
    """Within this, each expiry's volatility (by quotes, expiry, spot and time) and each leg's
    scenario values are worked out once and reused: the same numbers, since both are pure
    functions of what's in their key. Outside it every call works afresh."""
    token = _kept.set({})
    try:
        yield
    finally:
        _kept.reset(token)


def kept(kind: str) -> dict[tuple[object, ...], tuple[tuple[object, ...], object]] | None:
    """This calculation's kept results of one kind; None outside `solving_once`."""
    found = _kept.get()
    return None if found is None else found.setdefault(kind, {})


def snapshot_ids(snapshot: MarketSnapshot) -> tuple[tuple[int, int, int], tuple[object, ...]]:
    """What a kept result keys a snapshot by, and the objects that keep those ids taken."""
    held = (snapshot.options, snapshot.rates, snapshot.dividends)
    return (id(held[0]), id(held[1]), id(held[2])), held


def vol_curve(snapshot: MarketSnapshot, expiry: date, spot: float, now: datetime) -> VolCurve:
    """The expiry's volatility by strike (`_solve_vol_curve`); kept within `solving_once`."""
    store = kept("vol")
    ids, held = snapshot_ids(snapshot)
    key = (*ids, expiry, spot, now)
    if store is not None and (hit := store.get(key)) is not None and isinstance(hit[1], VolCurve):
        return hit[1]
    curve = _solve_vol_curve(snapshot, expiry, spot, now)
    if store is not None:
        store[key] = (held, curve)
    return curve


def _solve_vol_curve(snapshot: MarketSnapshot, expiry: date, spot: float, now: datetime) -> VolCurve:
    """The expiry's volatility by strike, solved from out-of-the-money mids with our own model.

    Puts below the spot, calls at or above it: out-of-the-money prices are all time value, so
    they pin volatility down best, and an in-the-money contract at the same strike is priced
    off the same IV (marks.py tests that). Solving at our spot, rate and
    dividends keeps the model consistent with the quotes; a vendor's IV is computed off its
    own spot (one vendor's sat about 0.4 vol points below its own SPY mids) and is used only
    when no out-of-the-money contract has a two-sided quote.

    Quotes whose spread is more than WIDE_SPREAD_FRACTION of their mid are skipped; if that
    leaves nothing to solve from, the vendor's IVs are used as before."""
    options = chain(snapshot, expiry)
    end = expiry_time(expiry)
    years = years_between(now, end)
    divs = cash_dividends(snapshot, now, end)
    points: list[tuple[float, float]] = []
    skipped = 0
    for right in (Right.PUT, Right.CALL):
        candidates = [
            q
            for q in options
            if q.contract.right is right
            and q.quote.mid is not None
            and (float(q.contract.strike) < spot) == (right is Right.PUT)
        ]
        tight = [q for q in candidates if not _wide(q)]
        skipped += len(candidates) - len(tight)
        otm = [(float(q.contract.strike), float(q.quote.mid or 0)) for q in tight]
        if not otm or years <= 0:
            continue
        strikes, mids = zip(*otm, strict=True)
        name = "put" if right is Right.PUT else "call"
        vols = implied_vols(
            list(mids), spot, list(strikes), years, snapshot_rate(snapshot, years), name, divs
        )
        points += [(k, float(v)) for k, v in zip(strikes, vols, strict=True) if math.isfinite(v)]
    if points:
        return VolCurve(sorted(points), "solved", skipped)
    by_strike: dict[float, list[float]] = {}
    for q in options:
        if q.iv is not None and math.isfinite(q.iv) and q.iv > 0:
            by_strike.setdefault(float(q.contract.strike), []).append(q.iv)
    if not by_strike:
        raise MissingMarketData(f"no implied volatility for the {expiry.isoformat()} expiry")
    return VolCurve(sorted((k, sum(v) / len(v)) for k, v in by_strike.items()), "vendor", skipped)


def _wide(q: OptionQuote) -> bool:
    bid, ask, mid = q.quote.bid, q.quote.ask, q.quote.mid
    if bid is None or ask is None or mid is None or mid <= 0:
        return True
    return float(ask - bid) / float(mid) > WIDE_SPREAD_FRACTION


def vol_at(curve: Sequence[tuple[float, float]], strike: float) -> float:
    """Linear in strike between known points, flat beyond them."""
    if strike <= curve[0][0]:
        return curve[0][1]
    for (k0, v0), (k1, v1) in pairwise(curve):
        if strike <= k1:
            return v0 + (v1 - v0) * (strike - k0) / (k1 - k0)
    return curve[-1][1]


def mid_pairs(options: Sequence[OptionQuote]) -> list[tuple[float, float, float]]:
    """(strike, call mid, put mid) for every strike quoted two-sided on both sides."""
    calls = {q.contract.strike: q.quote.mid for q in options if q.contract.right is Right.CALL}
    puts = {q.contract.strike: q.quote.mid for q in options if q.contract.right is Right.PUT}
    return [
        (float(k), float(c), float(p))
        for k, c in calls.items()
        if c is not None and (p := puts.get(k)) is not None
    ]


def parity_spot(snapshot: MarketSnapshot, expiry: date, now: datetime) -> float | None:
    """The spot put-call parity implies on the expiry's chain, None without a two-sided pair."""
    return _parity_spot(snapshot, chain(snapshot, expiry), expiry, now)


def forward_price(snapshot: MarketSnapshot, spot: float, expiry: date, now: datetime) -> float:
    """The forward to the expiry's close: spot less the present value of the dividends before
    it, grown at the expiry's rate."""
    end = expiry_time(expiry)
    years = years_between(now, end)
    rate = snapshot_rate(snapshot, years)
    pv_div = sum(d.amount * math.exp(-rate * d.years) for d in cash_dividends(snapshot, now, end))
    return (spot - pv_div) * math.exp(rate * years)


def _parity_spot(
    snapshot: MarketSnapshot, options: Sequence[OptionQuote], expiry: date, now: datetime
) -> float | None:
    pairs = mid_pairs(options)
    if not pairs:
        return None
    end = expiry_time(expiry)
    years = years_between(now, end)
    divs = cash_dividends(snapshot, now, end)
    rate = snapshot_rate(snapshot, years)
    pv_div = sum(d.amount * math.exp(-rate * d.years) for d in divs)
    # The strike where the call and put are closest in price is nearest the forward.
    pairs.sort(key=lambda kcp: abs(kcp[1] - kcp[2]))
    k, c, p = (np.array(x) for x in zip(*pairs[:_PARITY_STRIKES], strict=True))
    spots = c - p + k * math.exp(-rate * years) + pv_div  # European parity, the first guess
    if years > 0:
        for _ in range(_PARITY_ROUNDS):
            vol = implied_vols(c, spots, k, years, rate, "call", divs)
            if not np.isfinite(vol).any():
                break
            vol = np.where(np.isfinite(vol), vol, np.nanmedian(vol))
            model = american_price(spots, k, years, rate, vol, "call", divs) - american_price(
                spots, k, years, rate, vol, "put", divs
            )
            spots = spots + (c - p) - model
    return float(median(spots.tolist()))


def realized_vol(closes: Sequence[tuple[date, Decimal]], days: int = 252) -> float | None:
    """Annualized close-to-close volatility over the last `days` moves; None with too few closes."""
    prices = [float(c) for _, c in sorted(closes) if c > 0][-(days + 1) :]
    if len(prices) < 21:
        return None
    logs = np.diff(np.log(np.array(prices)))
    return float(np.std(logs, ddof=1) * math.sqrt(252))


def largest_daily_move(closes: Sequence[tuple[date, Decimal]]) -> float | None:
    """Largest absolute close-to-close move, as a fraction; None with fewer than two closes."""
    prices = [float(c) for _, c in sorted(closes) if c > 0]
    moves = [abs(b / a - 1) for a, b in pairwise(prices)]
    return max(moves, default=None)
