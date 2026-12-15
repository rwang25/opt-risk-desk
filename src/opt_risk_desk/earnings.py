"""The implied earnings move.

Method: take the volatility jump between the two
expiries around the earnings date; with only one expiry after it, back the event move out
of the at-the-money straddle price.

Term structure. With an expiry before the event (volatility sigma_b, no event in it) and one
after (sigma_a over T_a years), the event adds variance m^2 on top of ordinary diffusion:
sigma_a^2 T_a = sigma_b^2 T_a + m^2, so m = sqrt((sigma_a^2 - sigma_b^2) T_a). Afterward the
volatility is expected to fall back to sigma_b.

Straddle. With only an expiry after the event, the at-the-money straddle prices the whole
move to that expiry: expected absolute move = straddle / spot, and for a normal move one
standard deviation is that times sqrt(pi / 2). It counts the days around the event as part
of the event, so it overstates the event slightly, and it can't see a volatility drop
afterward, so post-event volatility stays at the current level. Both err toward a bigger
event, which is the safe side for a risk check.

The event happens at the open for "before_open"; otherwise (after the close, during the day,
or unknown) at the close, so an expiry on the event day only counts as "before" for an
after-close report.
"""

import math
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Literal

from opt_risk_desk.calendar import NEW_YORK, session_close
from opt_risk_desk.market import (
    MissingMarketData,
    chain,
    expiry_time,
    mid_pairs,
    vol_curve,
    years_between,
)
from opt_risk_desk.models import Event, MarketSnapshot


@dataclass(frozen=True)
class EventMove:
    move: float  # one standard deviation, as a fraction of spot
    post_event_iv: float
    method: Literal["term_structure", "straddle"]


def event_time(event: Event) -> datetime:
    if event.session == "before_open":
        return datetime.combine(event.event_date, time(9, 30), tzinfo=NEW_YORK)
    return session_close(event.event_date)


def implied_event_move(snapshot: MarketSnapshot, event: Event, spot: float, now: datetime) -> EventMove:
    at = event_time(event)
    expiries = sorted({q.contract.expiry for q in snapshot.options})
    before = [e for e in expiries if now < expiry_time(e) <= at]
    after = [e for e in expiries if expiry_time(e) > at]
    if not after:
        raise MissingMarketData(f"no option expiry after the {event.event_date.isoformat()} earnings")
    first_after = after[0]
    sigma_a = vol_curve(snapshot, first_after, spot, now).at(spot)
    if before:
        sigma_b = vol_curve(snapshot, before[-1], spot, now).at(spot)
        years = years_between(now, expiry_time(first_after))
        variance = max(0.0, (sigma_a**2 - sigma_b**2) * years)
        return EventMove(move=math.sqrt(variance), post_event_iv=sigma_b, method="term_structure")
    straddle = _atm_straddle(snapshot, first_after, spot)
    return EventMove(move=straddle / spot * math.sqrt(math.pi / 2), post_event_iv=sigma_a, method="straddle")


def _atm_straddle(snapshot: MarketSnapshot, expiry: date, spot: float) -> float:
    pairs = mid_pairs(chain(snapshot, expiry))
    if not pairs:
        raise MissingMarketData(f"no two-sided straddle on the {expiry.isoformat()} expiry")
    _, call, put = min(pairs, key=lambda kcp: abs(kcp[0] - spot))
    return call + put
