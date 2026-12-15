"""Properties any correct pricer satisfies, over random inputs."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from opt_risk_desk.pricing import (
    CashDividend,
    Right,
    american_price,
    black_scholes,
    implied_vol,
    implied_vols,
    tree_steps,
)

spots = st.floats(min_value=5, max_value=1000)
moneyness = st.floats(min_value=0.5, max_value=1.5)
years = st.floats(min_value=1 / 365, max_value=2)
rates = st.floats(min_value=0, max_value=0.08)
vols = st.floats(min_value=0.05, max_value=1.5)
rights = st.sampled_from(["call", "put"])
dividend_yields = st.floats(min_value=0, max_value=0.03)  # one cash dividend, as a share of spot
dividend_times = st.floats(min_value=0.05, max_value=0.95)  # as a share of the time to expiry


def _amer(s: float, k: float, t: float, r: float, v: float, right: Right, divs: list[CashDividend]) -> float:
    return float(american_price(s, k, t, r, v, right, divs)[0])


@given(spots, moneyness, years, rates, vols)
def test_put_call_parity(s: float, m: float, t: float, r: float, v: float) -> None:
    k = s * m
    c = black_scholes(s, k, t, r, v, "call")
    p = black_scholes(s, k, t, r, v, "put")
    assert math.isclose(c - p, s - k * math.exp(-r * t), rel_tol=1e-9, abs_tol=1e-9)


@given(spots, moneyness, years, rates, vols, dividend_yields, dividend_times)
def test_put_call_parity_with_a_cash_dividend(
    s: float, m: float, t: float, r: float, v: float, y: float, when: float
) -> None:
    k, div = s * m, CashDividend(years=t * when, amount=s * y)
    c = black_scholes(s, k, t, r, v, "call", [div])
    p = black_scholes(s, k, t, r, v, "put", [div])
    pv_div = div.amount * math.exp(-r * div.years)
    assert math.isclose(c - p, s - pv_div - k * math.exp(-r * t), rel_tol=1e-9, abs_tol=1e-9)


@given(spots, years, rates, vols)
def test_call_price_falls_as_strike_rises(s: float, t: float, r: float, v: float) -> None:
    assert black_scholes(s, s * 0.95, t, r, v, "call") >= black_scholes(s, s * 1.05, t, r, v, "call")


@settings(max_examples=60, deadline=None)
@given(spots, moneyness, years, rates, vols, rights)
def test_american_price_is_monotonic_in_strike(
    s: float, m: float, t: float, r: float, v: float, right: Right
) -> None:
    low, high = _amer(s, s * m, t, r, v, right, []), _amer(s, s * m * 1.02, t, r, v, right, [])
    tol = 1e-9 * s
    assert (low >= high - tol) if right == "call" else (low <= high + tol)


@settings(max_examples=60, deadline=None)
@given(spots, moneyness, years, rates, vols, rights)
def test_american_price_rises_with_time(
    s: float, m: float, t: float, r: float, v: float, right: Right
) -> None:
    # A longer-dated American option holds every right of the shorter one. The tree's
    # discretization error is ~0.1% of price, so allow that much.
    short, long = _amer(s, s * m, t, r, v, right, []), _amer(s, s * m, t * 1.5, r, v, right, [])
    assert long >= short * (1 - 1e-3) - 1e-6


@settings(max_examples=60, deadline=None)
@given(spots, moneyness, years, rates, vols, rights, dividend_yields, dividend_times)
def test_american_at_least_european_and_intrinsic(
    s: float, m: float, t: float, r: float, v: float, right: Right, y: float, when: float
) -> None:
    k, divs = s * m, [CashDividend(years=t * when, amount=s * y)]
    american = _amer(s, k, t, r, v, right, divs)
    european = black_scholes(s, k, t, r, v, right, divs)
    intrinsic = max(s - k, 0) if right == "call" else max(k - s, 0)
    assert american >= intrinsic - 1e-9
    assert american >= european * (1 - 1e-3) - 1e-6


@settings(max_examples=60, deadline=None)
@given(
    spots,
    st.floats(min_value=0.8, max_value=1.2),
    st.floats(min_value=7 / 365, max_value=1),
    rates,
    st.floats(min_value=0.08, max_value=1.2),
    rights,
)
def test_implied_vol_round_trip(s: float, m: float, t: float, r: float, v: float, right: Right) -> None:
    k = s * m
    price = _amer(s, k, t, r, v, right, [])
    if price - _amer(s, k, t, r, 0.005, right, []) < 0.005:  # volatility adds ~nothing: refused, tested below
        return
    solved = implied_vol(price, s, k, t, r, right)
    assert abs(_amer(s, k, t, r, solved, right, []) - price) < 0.001


@settings(max_examples=30, deadline=None)
@given(
    st.floats(min_value=20, max_value=800),
    st.floats(min_value=7 / 365, max_value=1),
    rates,
    st.floats(min_value=0.08, max_value=1.2),
    rights,
)
def test_implied_vols_match_the_one_at_a_time_solver(
    s: float, t: float, r: float, v: float, right: Right
) -> None:
    strikes = [s * m for m in (0.7, 0.85, 0.95, 1.0, 1.05, 1.15, 1.3)]
    prices = [_amer(s, k, t, r, v, right, []) for k in strikes]
    batch = implied_vols(prices, s, strikes, t, r, right)
    for k, p, solved in zip(strikes, prices, batch, strict=True):
        if p - _amer(s, k, t, r, 0.005, right, []) < 0.005:
            continue  # no time value to solve from; either answer is fine
        assert abs(_amer(s, k, t, r, float(solved), right, []) - p) < 0.001
        assert float(solved) == pytest.approx(implied_vol(p, s, k, t, r, right), abs=1e-5)
    assert np.isnan(implied_vols([-1.0], s, [s], t, r, right)[0])


def test_implied_vol_refuses_a_price_below_intrinsic() -> None:
    with pytest.raises(ValueError):
        implied_vol(4.0, 100, 105, 0.1, 0.04, "put")


@settings(max_examples=60, deadline=None)
@given(spots, st.floats(min_value=14 / 365, max_value=1), rates, st.floats(min_value=0.1, max_value=0.8))
def test_short_gamma_losses_accelerate(s: float, t: float, r: float, v: float) -> None:
    """A short at-the-money straddle loses more than twice as much on a 2 SD move as on 1 SD."""

    def straddle(spot: float) -> float:
        return _amer(spot, s, t, r, v, "call", []) + _amer(spot, s, t, r, v, "put", [])

    sd = s * v * math.sqrt(t)
    now = straddle(s)
    for sign in (1, -1):
        loss_1, loss_2 = straddle(s + sign * sd) - now, straddle(s + sign * 2 * sd) - now
        assert loss_1 > 0
        assert loss_2 > 2 * loss_1


def test_tree_steps_stay_at_151_without_a_dividend_inside_the_life() -> None:
    assert tree_steps(0.5) == 151
    assert tree_steps(0.5, [CashDividend(0.6, 1.0)]) == 151  # goes ex after expiry


def test_tree_steps_put_a_node_on_the_ex_date_when_one_fits() -> None:
    # Ex-date a third of the way to expiry: 303 steps put node 101 exactly on it.
    assert tree_steps(21 / 365, [CashDividend(7 / 365, 1.0)]) == 303


def test_after_the_deadline_a_call_prices_as_if_on_the_stock_without_the_dividend() -> None:
    # Overnight before the ex-date: the dividend still comes off the spot but can't be captured.
    div = CashDividend(years=0.0015, amount=5.0, exercise_by=-0.0005)
    ours = american_price(120, 100, 0.05, 0.04, 0.25, "call", [div])[0]
    escrowed = 120 - 5.0 * math.exp(-0.04 * 0.0015)
    assert ours == pytest.approx(american_price(escrowed, 100, 0.05, 0.04, 0.25, "call")[0], abs=1e-12)
    assert ours < 120 - 100  # capturing the dividend by exercising now is no longer possible


def test_an_earlier_deadline_is_worth_less_to_a_call() -> None:
    late = CashDividend(years=10 / 365, amount=4.34)
    early = CashDividend(years=10 / 365, amount=4.34, exercise_by=(10 - 17.5 / 24) / 365)
    args = (185.0, 185.0, 20 / 365, 0.0, 0.0859375, "call")
    assert _amer(*args, [early]) < _amer(*args, [late]) - 0.02
