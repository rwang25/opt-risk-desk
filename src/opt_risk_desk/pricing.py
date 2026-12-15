"""Option repricing.

- black_scholes(): European price, used where early exercise cannot matter and in tests.
- american_price(): Leisen-Reimer binomial tree, vectorized with NumPy across spots and
  volatilities; this is what the scenario grid uses.
- binomial_american(): fine Cox-Ross-Rubinstein tree, the reference american_price() is
  tested against. Same dividend treatment, so the two are comparable.
- implied_vol(), implied_vols(): solve the American price for volatility, one contract or a
  whole strip of strikes at once. Volatility is always solved from quotes with this model:
  a vendor's IV comes from its own spot, rate and model, and doesn't reprice its own quotes here.

Why a tree and not Bjerksund-Stensland: BjS 2002 is a lower bound
that underprices American puts by up to ~2% at low volatility and 5% rates, outside the
reference tolerance (1 cent or 0.5%). Leisen-Reimer converges fast enough that ~150 steps
stay within 0.1% of a 5000-step tree, and vectorizing across scenarios keeps a full scenario
grid fast.

Discrete cash dividends use the escrowed model: the tree is built on the spot minus the
present value of the dividends paid before expiry, and exercise pays the real stock price
(escrowed price plus the value of the dividends still attached). A dividend stays attached
for exercise until its deadline, the close before the ex-date (CashDividend.exercise_by):
an exercise after that settles into stock that has already gone ex.

Where the nodes fall matters with a dividend: a call worth exercising just before the
deadline loses value if the last node before it comes early (151 steps over 20 days leave
up to 3 hours; 1.6 hours put one at-the-money call 1% low). So when a deadline falls inside
the option's life, the tree takes 301 to 601 steps, choosing the count that puts a node
closest to (at or just before) every deadline. Odd counts only: Leisen-Reimer is built for
them, and even counts measured worse. Against QuantLib's escrowed finite-difference engine
the worst miss measured was 0.47%, on short-dated calls near the money (the tolerance is
0.5%); 151 steps failed the tolerance there. Contracts with no dividend in their life keep
151 steps.

Time is in years of calendar time (days / 365); rates are continuously compounded.
Floats are fine inside pricing; convert to Decimal at the boundary.
"""
# scipy ships no type stubs; keep that untyped surface in this module.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import ndtr

Right = Literal["call", "put"]
FloatArray = NDArray[np.float64]

TREE_STEPS = 151  # Leisen-Reimer needs an odd count
DIVIDEND_STEPS = (301, 601)  # the range searched for a node on each ex-date
_MIN_VOL = 0.005  # half a vol point; below this the tree degenerates
_MIN_SPOT = 1e-8


@dataclass(frozen=True)
class CashDividend:
    years: float  # time from valuation to the ex-dividend instant (the stock drops at the open)
    amount: float  # per share
    # Time to the last moment an exercise still captures the dividend: the close before the
    # ex-date, since exercise settles into the stock the next morning. None means `years`.
    # Negative once that deadline has passed but the stock hasn't gone ex (overnight).
    exercise_by: float | None = None

    @property
    def deadline(self) -> float:
        return self.years if self.exercise_by is None else self.exercise_by


def black_scholes(
    spot: float,
    strike: float,
    years: float,
    rate: float,
    vol: float,
    right: Right,
    dividends: Sequence[CashDividend] = (),
) -> float:
    s = np.maximum(_arr(spot) - _pv_dividends(dividends, years, rate), _MIN_SPOT)
    if years <= 0:
        return float(_intrinsic(_arr(spot), strike, right)[0])
    sq = max(vol, _MIN_VOL) * math.sqrt(years)
    d1 = (np.log(s / strike) + (rate + sq * sq / (2 * years)) * years) / sq
    d2 = d1 - sq
    disc = math.exp(-rate * years)
    if right == "call":
        value = s * _ncdf(d1) - strike * disc * _ncdf(d2)
    else:
        value = strike * disc * _ncdf(-d2) - s * _ncdf(-d1)
    return float(value[0])


def american_price(
    spot: ArrayLike,
    strike: ArrayLike,
    years: float,
    rate: float,
    vol: ArrayLike,
    right: Right,
    dividends: Sequence[CashDividend] = (),
    steps: int | None = None,
) -> FloatArray:
    """Leisen-Reimer tree with escrowed dividends; spot, strike and vol broadcast together.

    `steps` defaults to tree_steps(years, dividends)."""
    s_raw, k_raw, v_raw = np.broadcast_arrays(_arr(spot), _arr(strike), np.maximum(_arr(vol), _MIN_VOL))
    s, k, v = (x.astype(np.float64).ravel() for x in (s_raw, k_raw, v_raw))
    if years <= 0:
        return _intrinsic(s, k, right)
    n = (steps or tree_steps(years, dividends)) | 1
    dt = years / n
    escrowed = np.maximum(s - _pv_dividends(dividends, years, rate), _MIN_SPOT)
    sq = v * math.sqrt(years)
    d1 = (np.log(escrowed / k) + (rate + v * v / 2) * years) / sq
    d2 = d1 - sq
    p = _peizer_pratt(d2, n)
    growth = math.exp(rate * dt)
    log_u = np.log(growth * _peizer_pratt(d1, n) / p)
    log_d = np.log((growth - p * np.exp(log_u)) / (1 - p))
    disc = 1 / growth
    log_s = np.log(escrowed)
    # Arrays are nodes x contracts, so each step's slice is one contiguous block. Node j at a
    # step is the top node times (d/u)^j: one exp table, then a multiply per step.
    down_steps = np.exp(np.arange(n + 1, dtype=np.float64)[:, None] * (log_d - log_u))
    sign = 1.0 if right == "call" else -1.0  # exercise pays sign * (S - K), floored at 0
    up_w, down_w = disc * p, disc * (1 - p)

    def exercise(step: int) -> FloatArray:
        x = np.exp(log_s + step * log_u) * down_steps[: step + 1]
        x += _pv_attached(dividends, step * dt, years, rate, dt)
        x -= k
        x *= sign
        return np.maximum(x, 0.0, out=x)

    value = exercise(n)
    for step in range(n - 1, -1, -1):
        cont = value[:-1] * up_w
        cont += value[1:] * down_w
        value = np.maximum(cont, exercise(step), out=cont)
    return value[0]


def american_prices_side_by_side(
    spots: FloatArray,
    strikes: Sequence[float],
    vols: Sequence[FloatArray],
    years: float,
    rate: float,
    right: Right,
    dividends: Sequence[CashDividend] = (),
) -> list[FloatArray]:
    """american_price() for several strikes on one expiry and right at the same points, in one
    tree: `vols[j]` is strike j's volatility at each spot. Every column of the tree is worked out
    on its own, so each strike's values are what pricing it alone gives, bit for bit;
    one tree instead of one per strike is the speed."""
    n = len(spots)
    price = american_price(
        np.tile(spots, len(strikes)),
        np.repeat(np.asarray(strikes, dtype=np.float64), n),
        years,
        rate,
        np.concatenate(vols),
        right,
        dividends,
    )
    return [price[j * n : (j + 1) * n] for j in range(len(strikes))]


def binomial_american(
    spot: float,
    strike: float,
    years: float,
    rate: float,
    vol: float,
    right: Right,
    dividends: Sequence[CashDividend] = (),
    steps: int = 2000,
) -> float:
    """Reference: CRR tree on the escrowed price, plain and slow on purpose."""
    if years <= 0:
        return float(_intrinsic(_arr(spot), strike, right)[0])
    dt = years / steps
    u = math.exp(vol * math.sqrt(dt))
    d = 1 / u
    p = (math.exp(rate * dt) - d) / (u - d)
    disc = math.exp(-rate * dt)
    s0 = max(spot - float(_pv_dividends(dividends, years, rate)[0]), _MIN_SPOT)

    def stock(step: int) -> FloatArray:
        j = np.arange(step + 1, dtype=np.float64)
        return s0 * u ** (step - 2 * j) + _pv_attached(dividends, step * dt, years, rate, dt)

    value = _intrinsic(stock(steps), strike, right)
    for step in range(steps - 1, -1, -1):
        cont = disc * (p * value[:-1] + (1 - p) * value[1:])
        value = np.maximum(cont, _intrinsic(stock(step), strike, right))
    return float(value[0])


def implied_vol(
    price: float,
    spot: float,
    strike: float,
    years: float,
    rate: float,
    right: Right,
    dividends: Sequence[CashDividend] = (),
) -> float:
    """Volatility at which the American price equals `price`.

    Raises ValueError when no volatility fits: a price at or below intrinsic value (no time
    value left to solve from), or above what any volatility up to 500% gives.
    """
    lo, hi = 1e-3, 5.0

    def f(v: float) -> float:
        return _one(spot, strike, years, rate, v, right, dividends) - price

    if years <= 0:
        raise ValueError("no implied volatility at or after expiry")
    f_lo, f_hi = f(lo), f(hi)
    if f_lo >= 0 or f_hi <= 0:
        fits = f"{f_lo + price:.4f}..{f_hi + price:.4f}"
        raise ValueError(f"no implied volatility fits price {price}: volatility spans {fits}")
    return float(cast(float, brentq(f, lo, hi, xtol=1e-8)))


def implied_vols(
    prices: ArrayLike,
    spot: ArrayLike,
    strikes: ArrayLike,
    years: float,
    rate: float,
    right: Right,
    dividends: Sequence[CashDividend] = (),
) -> FloatArray:
    """implied_vol() for many strikes at once; NaN where no volatility fits.

    Illinois-style regula falsi on 0.001..5, all strikes in one tree per step. Price is smooth
    and increasing in volatility, so it converges in about ten steps; it stops once every
    price is matched to 1e-7 or the bracket is under 1e-7 wide."""
    price = _arr(prices)
    k = np.broadcast_to(_arr(strikes), price.shape)
    spot = np.broadcast_to(_arr(spot), price.shape)
    if years <= 0:
        return np.full(price.shape, np.nan)

    def f(v: FloatArray) -> FloatArray:
        return american_price(spot, k, years, rate, v, right, dividends) - price

    lo, hi = np.full(price.shape, 1e-3), np.full(price.shape, 5.0)
    f_lo, f_hi = f(lo), f(hi)
    fits = (f_lo < 0) & (f_hi > 0)
    f_lo, f_hi = np.where(fits, f_lo, -1.0), np.where(fits, f_hi, 1.0)
    x = lo
    last = np.zeros(price.shape)  # +1 when hi moved last step, -1 when lo did
    for _ in range(60):
        x = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
        fx = f(x)
        if np.all((np.abs(fx) < 1e-7) | (hi - lo < 1e-7) | ~fits):
            break
        new_lo = fx < 0
        # Illinois: when the same end moves twice running, halve the other end's value.
        f_hi = np.where(new_lo & (last < 0), f_hi / 2, f_hi)
        f_lo = np.where(~new_lo & (last > 0), f_lo / 2, f_lo)
        lo, f_lo = np.where(new_lo, x, lo), np.where(new_lo, fx, f_lo)
        hi, f_hi = np.where(new_lo, hi, x), np.where(new_lo, f_hi, fx)
        last = np.where(new_lo, -1.0, 1.0)
    return np.where(fits, x, np.nan)


def tree_steps(years: float, dividends: Sequence[CashDividend] = ()) -> int:
    """Steps for american_price(): 151, or with a dividend deadline inside the option's life
    the odd count in 301..601 that puts a node closest to every deadline (at or just before).

    Gaps within 1% of a 151-step interval of the best count as equal and the fewest steps
    win, since time grows with the square of the steps."""
    ex = [d.deadline for d in dividends if 0 < d.deadline < years and d.years <= years]
    if not ex:
        return TREE_STEPS
    lo, hi = DIVIDEND_STEPS
    gaps = {n: max(_gap(t, years / n) for t in ex) for n in range(lo, hi + 1, 2)}
    best = min(gaps.values())
    return min(n for n, g in gaps.items() if g <= best + 0.01 * years / TREE_STEPS)


# --- internals -------------------------------------------------------------------------


def _gap(ex: float, dt: float) -> float:
    """Time from the last node at or before `ex` to `ex`."""
    return ex - math.floor(ex / dt + 1e-6) * dt


def _pv_attached(dividends: Sequence[CashDividend], t: float, years: float, rate: float, dt: float) -> float:
    """Value at time `t` of the dividends an exercise at `t` still captures: those going ex
    by expiry whose deadline is at or after `t` (a node on the deadline is the last chance)."""
    tol = dt * 1e-6
    return sum(
        d.amount * math.exp(-rate * (d.years - t))
        for d in dividends
        if 0 < d.years <= years and d.deadline >= t - tol
    )


def _one(
    spot: float,
    strike: float,
    years: float,
    rate: float,
    vol: float,
    right: Right,
    dividends: Sequence[CashDividend],
) -> float:
    return float(american_price(spot, strike, years, rate, vol, right, dividends)[0])


def _arr(x: ArrayLike) -> FloatArray:
    return np.atleast_1d(np.asarray(x, dtype=np.float64))


def _ncdf(x: FloatArray) -> FloatArray:
    return cast(FloatArray, ndtr(x))


def _intrinsic(s: FloatArray, strike: float | FloatArray, right: Right) -> FloatArray:
    return np.maximum(s - strike, 0.0) if right == "call" else np.maximum(strike - s, 0.0)


def _pv_dividends(dividends: Sequence[CashDividend], years: float, rate: float) -> FloatArray:
    """Present value of the dividends going ex after now and on or before `years`."""
    return _arr(sum(d.amount * math.exp(-rate * d.years) for d in dividends if 0 < d.years <= years))


def _peizer_pratt(z: FloatArray, n: int) -> FloatArray:
    """Peizer-Pratt method 2 inversion: the binomial probability matching N(z) for n steps."""
    x = z / (n + 1 / 3 + 0.1 / (n + 1))
    p = 0.5 + np.sign(z) * np.sqrt(0.25 - 0.25 * np.exp(-x * x * (n + 1 / 6)))
    # Far from the money the probability rounds to 0 or 1; keep the tree well defined.
    return np.clip(p, 1e-12, 1 - 1e-12)
