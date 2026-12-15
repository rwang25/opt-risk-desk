"""Our model marks against quotes and the broker's marks (a mark passes within half the spread).

Volatility is solved from out-of-the-money mids (market.vol_curve), so an
out-of-the-money contract reprices to its own mid by construction. The real test is the
in-the-money side: each one is priced off the IV of the out-of-the-money contract at its
strike, which checks the spot, rate, dividends and early exercise against real prices. A
mark is good when the gap is at most half the bid-ask spread, the most a mid can be off
from a fair fill. Held legs are also compared with the broker's own mark.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from opt_risk_desk.market import (
    MissingMarketData,
    VolCurve,
    cash_dividends,
    chain,
    expiry_time,
    right_of,
    spot_for,
    vol_curve,
    years_between,
)
from opt_risk_desk.models import MarketSnapshot, OptionQuote, Right
from opt_risk_desk.pricing import american_price
from opt_risk_desk.rates import snapshot_rate


@dataclass(frozen=True)
class MarkCheck:
    occ_symbol: str
    model: float
    mid: float
    half_spread: float
    broker: float | None  # the broker's own mark, for held legs
    spot: float
    spot_source: str
    iv: float
    iv_source: str
    in_the_money: bool

    @property
    def model_vs_mid(self) -> float:
        return self.model - self.mid

    @property
    def within_half_spread_of_mid(self) -> bool:
        return abs(self.model_vs_mid) <= self.half_spread + 1e-9

    @property
    def within_half_spread_of_broker(self) -> bool | None:
        return None if self.broker is None else abs(self.model - self.broker) <= self.half_spread + 1e-9


def check_marks(
    snapshot: MarketSnapshot, now: datetime, broker_marks: Mapping[str, Decimal] | None = None
) -> tuple[list[MarkCheck], list[str]]:
    """Every two-sided contract in the snapshot, with what was skipped and why."""
    broker_marks = broker_marks or {}
    checks: list[MarkCheck] = []
    skipped: list[str] = []
    for expiry in sorted({q.contract.expiry for q in snapshot.options}):
        try:
            spot = spot_for(snapshot, expiry, now)
            curve = vol_curve(snapshot, expiry, spot.price, now)
        except MissingMarketData as e:
            skipped.append(f"{expiry.isoformat()}: {e}")
            continue
        for q in chain(snapshot, expiry):
            result = _check(
                snapshot, q, spot.price, spot.source, curve, now, broker_marks.get(q.contract.occ_symbol)
            )
            if isinstance(result, str):
                skipped.append(result)
            else:
                checks.append(result)
    return checks, skipped


def hit_rate(flags: Sequence[bool]) -> float | None:
    return None if not flags else sum(flags) / len(flags)


def _check(
    snapshot: MarketSnapshot,
    q: OptionQuote,
    spot: float,
    spot_source: str,
    curve: VolCurve,
    now: datetime,
    broker: Decimal | None,
) -> MarkCheck | str:
    name = q.contract.occ_symbol.strip()
    bid, ask, mid = q.quote.bid, q.quote.ask, q.quote.mid
    if bid is None or ask is None or mid is None:
        return f"{name}: one-sided quote"
    strike = float(q.contract.strike)
    call = q.contract.right is Right.CALL
    intrinsic = max(spot - strike, 0.0) if call else max(strike - spot, 0.0)
    if float(ask) < intrinsic:
        return f"{name}: ask {ask} is below intrinsic value {intrinsic:.2f} (a stale quote)"
    vol = curve.at(strike)
    end = expiry_time(q.contract.expiry)
    years = years_between(now, end)
    model = american_price(
        spot,
        strike,
        years,
        snapshot_rate(snapshot, years),
        vol,
        right_of(q.contract),
        cash_dividends(snapshot, now, end),
    )[0]
    return MarkCheck(
        occ_symbol=q.contract.occ_symbol,
        model=float(model),
        mid=float(mid),
        half_spread=float(ask - bid) / 2,
        broker=None if broker is None else float(broker),
        spot=spot,
        spot_source=spot_source,
        iv=vol,
        iv_source=curve.source,
        in_the_money=intrinsic > 0,
    )
