"""Synthetic option chains priced by our own model, so scenario tests know the true inputs."""

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from opt_risk_desk.market import cash_dividends, expiry_time, years_between
from opt_risk_desk.models import (
    Dividend,
    MarketSnapshot,
    OptionContract,
    OptionLeg,
    OptionQuote,
    Quote,
    RateCurve,
    Right,
)
from opt_risk_desk.pricing import american_price

NOW = datetime(2026, 10, 15, 15, 0, tzinfo=UTC)  # Thursday, 11:00 New York
NOV = date(2026, 11, 20)
RATE = 0.04


def occ(symbol: str, expiry: date, right: Right, strike: float) -> str:
    code = "C" if right is Right.CALL else "P"
    return f"{symbol:<6}{expiry:%y%m%d}{code}{round(strike * 1000):08d}"


def contract(right: Right, strike: float, expiry: date = NOV, symbol: str = "XYZ") -> OptionContract:
    return OptionContract(
        occ_symbol=occ(symbol, expiry, right, strike),
        underlying=symbol,
        right=right,
        strike=Decimal(str(strike)),
        expiry=expiry,
    )


def leg(right: Right, strike: float, qty: int, expiry: date = NOV, symbol: str = "XYZ") -> OptionLeg:
    return OptionLeg(contract=contract(right, strike, expiry, symbol), quantity=qty)


def skew(strike: float, spot: float, atm: float) -> float:
    """A gentle put skew: +1 vol point per 5% below spot."""
    return atm + 0.2 * (spot - strike) / spot


def snapshot(
    *,
    spot: float = 100.0,
    vols: dict[date, float] | None = None,
    strikes: tuple[float, ...] = tuple(float(k) for k in range(70, 135, 5)),
    half_spread: float = 0.05,
    stock_age: timedelta = timedelta(seconds=2),
    stock_mid_error: float = 0.0,
    with_iv: bool = True,
    dividends: list[Dividend] | None = None,
    largest_daily_move: float | None = 0.12,
    symbol: str = "XYZ",
    now: datetime = NOW,
    smile: Callable[[float], float] | None = None,
) -> MarketSnapshot:
    """`smile` gives each strike's volatility in place of the gentle skew around `vols`."""
    vols = vols or {NOV: 0.30}
    snap = MarketSnapshot(
        as_of=now,
        underlying=Quote(symbol=symbol, bid=Decimal("0"), ask=Decimal("0"), as_of=now),
        options=[],
        dividends=dividends or [],
        rates=RateCurve.flat(RATE),
        source="synthetic",
        largest_daily_move=largest_daily_move,
    )
    options: list[OptionQuote] = []
    for expiry, atm in vols.items():
        end = expiry_time(expiry)
        years = years_between(now, end)
        divs = cash_dividends(snap, now, end)
        for k in strikes:
            for right in (Right.CALL, Right.PUT):
                v = smile(k) if smile else skew(k, spot, atm)
                name = "call" if right is Right.CALL else "put"
                price = float(american_price(spot, k, years, RATE, v, name, divs)[0])
                bid = max(round(price - half_spread, 2), 0.0)
                ask = round(price + half_spread, 2)
                options.append(
                    OptionQuote(
                        contract=contract(right, k, expiry, symbol),
                        quote=Quote(
                            symbol=occ(symbol, expiry, right, k),
                            bid=Decimal(str(bid)) if bid > 0 else None,
                            ask=Decimal(str(ask)),
                            as_of=now - timedelta(seconds=1),
                        ),
                        iv=v if with_iv else None,
                    )
                )
    stock_mid = spot + stock_mid_error
    stock = Quote(
        symbol=symbol,
        bid=Decimal(str(round(stock_mid - 0.01, 2))),
        ask=Decimal(str(round(stock_mid + 0.01, 2))),
        as_of=now - stock_age,
    )
    return snap.model_copy(update={"underlying": stock, "options": options})
