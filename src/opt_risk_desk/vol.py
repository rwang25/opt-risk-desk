"""How volatility moves with the stock, the implied move, and risk-neutral odds.

Defaults:
- Volatility response: down moves add about 2.5 vol points per standard deviation, up moves
  subtract about 1 (models.VolResponse, which can be fit per underlying). The low assumption takes half
  the middle response, the high one double.
- Skew steepening: when volatility rises on a down move, a strike K
  below the forward F rises more than at the money: shift(K) = shift_ATM x (1 + beta x z), with
  z = ln(F/K) / (atm_vol x sqrt(T)) capped at 3. Falling volatility, up moves (the +2 SD
  stress row) and strikes at or above the forward stay parallel. beta and the points per SD
  can be fit per underlying and reach
  the pricer on the snapshot (MarketSnapshot.vol_response); without one, beta is 0 (parallel).
- Implied move: spot x at-the-money vol x sqrt(trading days / 252).
- Odds: risk-neutral, from option prices. The chance of ending below a strike is the slope of
  European put prices across strikes on the volatility curve, so the skew counts, not only the
  volatility at that strike.
"""

import math

import numpy as np
import numpy.typing as npt

from opt_risk_desk.models import MarketSnapshot, VolRange, VolResponse

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

LOW_SCALE, HIGH_SCALE = 0.5, 2.0
MIN_VOL = 0.01  # a shifted volatility never drops below 1%
SKEW_Z_CAP = 3.0


DEFAULT_RESPONSE = VolResponse()  # defaults, parallel shift


def responses_for(snapshot: MarketSnapshot) -> list[VolResponse]:
    """The responses to price `snapshot` under: its resolved fit, or the candidates when it has
    none (the caller keeps the larger loss), or the defaults when nothing was resolved."""
    used = snapshot.vol_response
    return list(used.responses) if used is not None else [DEFAULT_RESPONSE]


def grid_vol_shift(sds: float, response: VolResponse = DEFAULT_RESPONSE) -> VolRange:
    """Volatility change for a stock move of `sds` standard deviations (negative = down)."""
    mid = (-sds * response.down if sds < 0 else -sds * response.up) + 0.0  # no -0.0
    return _scaled(mid)


def stress_vol_shift(sds: float, response: VolResponse = DEFAULT_RESPONSE) -> VolRange:
    """The 2 SD stress rows assume volatility rises whichever way the stock moves."""
    return _scaled(abs(sds) * response.down)


def shifted(vol: float, shifts: FloatArray, skew: float, down: BoolArray) -> FloatArray:
    """One strike's volatility after each scenario's shift. A rise on a down move is scaled by
    the strike's `skew` factor (skew_factor); a fall, or any shift on a move up, is parallel."""
    return np.maximum(vol + np.where((shifts > 0) & down, shifts * skew, shifts), MIN_VOL)


def skew_factor(strike: float, forward: float, atm_vol: float, years: float, beta: float) -> float:
    """How much more than at the money a strike's volatility rises: 1 + beta x z below the
    forward, 1 at or above it."""
    return 1.0 + beta * skew_z(strike, forward, atm_vol, years)


def skew_z(strike: float, forward: float, atm_vol: float, years: float) -> float:
    """How far a strike sits below the forward, in SDs to expiry, capped at SKEW_Z_CAP; 0 at or
    above the forward. Used by the grid (skew_factor)."""
    if strike >= forward or years <= 0 or atm_vol <= 0:
        return 0.0
    return min(SKEW_Z_CAP, math.log(forward / strike) / (atm_vol * math.sqrt(years)))


def implied_move_fraction(atm_vol: float, trading_days: int) -> float:
    """One standard deviation over the horizon, as a fraction of spot. A same-day horizon
    counts as one trading day, so an expiring position still gets a real move."""
    return atm_vol * math.sqrt(max(trading_days, 1) / 252)


def chance_below(
    spot: float,
    target: float,
    years: float,
    rate: float,
    vol: float,
    slope: float = 0.0,
    dividends: float = 0.0,
) -> float:
    """Risk-neutral chance the stock ends below `target` after `years`, from the slope of
    European put prices in strike: e^(rT) dP/dK = N(-d2) + K phi(d2) sqrt(T) dvol/dK.

    `vol` and `slope` are the volatility curve's level and slope (dvol/dK) at the target; a
    flat curve (slope 0) leaves the lognormal N(-d2). `dividends` is the present value of the
    dividends paid before then, which comes off the spot as the pricer escrows it. A skew
    steeper than option prices allow can put the result outside [0, 1]; the caller decides
    what to do with that."""
    if target <= 0:
        return 0.0
    net = spot - dividends
    if years <= 0:
        return 1.0 if net < target else 0.0
    d2 = _d2(net, target, years, rate, vol)
    density = math.exp(-d2 * d2 / 2) / math.sqrt(2 * math.pi)
    return 0.5 * math.erfc(d2 / math.sqrt(2)) + target * density * math.sqrt(years) * slope


def _d2(spot: float, target: float, years: float, rate: float, vol: float) -> float:
    return (math.log(spot / target) + (rate - vol * vol / 2) * years) / (vol * math.sqrt(years))


def _scaled(mid: float) -> VolRange:
    return VolRange(low=mid * LOW_SCALE, mid=mid, high=mid * HIGH_SCALE)
