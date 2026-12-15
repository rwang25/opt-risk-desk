"""Our pricers against QuantLib, the independent reference (a test-only dependency).

Tolerances: Black-Scholes and binomial prices within 0.1%
of QuantLib; the grid's American pricer within 1 cent or 0.5% of the fine reference tree.
Differences under a tenth of a cent always pass, since 0.1% of a near-worthless option is noise.
There are no per-contract Greeks: the scenario view's dollar sensitivities reprice the whole
position on the same tree, so the tree's prices are what gets checked.
"""
# QuantLib's SWIG bindings are untyped; keep that surface in this module.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false

import QuantLib as ql  # type: ignore[import-untyped]
from hypothesis import example, given, settings
from hypothesis import strategies as st

from opt_risk_desk.pricing import (
    CashDividend,
    Right,
    american_price,
    binomial_american,
    black_scholes,
)

TODAY = ql.Date(15, 10, 2026)
DC = ql.Actual365Fixed()

spots = st.floats(min_value=5, max_value=1000)
moneyness = st.floats(min_value=0.7, max_value=1.3)
days = st.integers(min_value=3, max_value=540)
rates = st.floats(min_value=0, max_value=0.07)
vols = st.floats(min_value=0.08, max_value=1.2)
rights = st.sampled_from(["call", "put"])


def _close(ours: float, ref: float, rel: float, abs_: float = 0.01 * 0.1) -> bool:
    return abs(ours - ref) <= max(rel * abs(ref), abs_)


def _ql_option(
    s: float,
    k: float,
    n_days: int,
    r: float,
    v: float,
    right: Right,
    american: bool,
    divs: list[tuple[int, float]] | None = None,
    engine: str = "analytic",
) -> ql.VanillaOption:
    ql.Settings.instance().evaluationDate = TODAY
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(s)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, 0.0, DC)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, r, DC)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), v, DC)),
    )
    kind = ql.Option.Call if right == "call" else ql.Option.Put
    expiry = TODAY + n_days
    exercise = ql.AmericanExercise(TODAY, expiry) if american else ql.EuropeanExercise(expiry)
    option = ql.VanillaOption(ql.PlainVanillaPayoff(kind, k), exercise)
    if engine == "analytic":
        option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    elif engine == "crr":
        option.setPricingEngine(ql.BinomialVanillaEngine(process, "crr", 2000))
    else:  # finite differences, escrowed cash dividends: the same model as ours
        schedule = ql.DividendVector([TODAY + d for d, _ in divs or []], [a for _, a in divs or []])
        option.setPricingEngine(
            ql.FdBlackScholesVanillaEngine(
                process,
                schedule,
                600,
                600,
                0,
                ql.FdmSchemeDesc.Douglas(),
                False,
                -ql.nullDouble(),
                ql.FdBlackScholesVanillaEngine.Escrowed,
            )
        )
    return option


@given(spots, moneyness, days, rates, vols, rights)
def test_black_scholes_matches_quantlib(s: float, m: float, n: int, r: float, v: float, right: Right) -> None:
    ref = _ql_option(s, s * m, n, r, v, right, american=False).NPV()
    assert _close(black_scholes(s, s * m, n / 365, r, v, right), ref, 1e-3)


@settings(max_examples=25, deadline=None)
@given(spots, moneyness, days, rates, vols, rights)
def test_reference_tree_matches_quantlib_crr(
    s: float, m: float, n: int, r: float, v: float, right: Right
) -> None:
    ref = _ql_option(s, s * m, n, r, v, right, american=True, engine="crr").NPV()
    assert _close(binomial_american(s, s * m, n / 365, r, v, right), ref, 1e-3)


@settings(max_examples=25, deadline=None)
@given(
    spots,
    moneyness,
    st.integers(min_value=20, max_value=540),
    rates,
    vols,
    rights,
    st.floats(min_value=0.002, max_value=0.03),
    st.floats(min_value=0.05, max_value=0.95),
)
# Found by Hypothesis: nearly all the value is exercise just before the ex-date, and 151
# steps left the last node before it 1.6 hours early, which priced it 1% low.
@example(185.0, 1.0, 20, 0.0, 0.0859375, "call", 0.0234595, 0.5)
# 303 steps put a node exactly on the ex instant; it must count as the last chance to exercise.
@example(500.0, 1.0, 21, 0.0, 0.0859375, "call", 0.0234595, 1 / 3)
def test_grid_pricer_matches_quantlib_with_a_cash_dividend(
    s: float, m: float, n: int, r: float, v: float, right: Right, y: float, when: float
) -> None:
    ex_day = max(1, round(n * when))
    amount = round(s * y, 2)
    ref = _ql_option(s, s * m, n, r, v, right, True, [(ex_day, amount)], engine="fd").NPV()
    ours = american_price(s, s * m, n / 365, r, v, right, [CashDividend(ex_day / 365, amount)])[0]
    assert _close(float(ours), ref, 5e-3, 0.01)


@settings(max_examples=40, deadline=None)
@given(spots, moneyness, days, rates, vols, rights)
def test_grid_pricer_matches_the_reference_tree(
    s: float, m: float, n: int, r: float, v: float, right: Right
) -> None:
    ours = american_price(s, s * m, n / 365, r, v, right)[0]
    assert _close(float(ours), binomial_american(s, s * m, n / 365, r, v, right), 5e-3, 0.01)


def test_quantlib_dates_match_our_year_fraction() -> None:
    assert DC.yearFraction(TODAY, TODAY + 365) == 1.0


@settings(max_examples=15, deadline=None)
@given(
    spots,
    moneyness,
    st.integers(min_value=20, max_value=200),
    rates,
    vols,
    rights,
    st.floats(min_value=0.002, max_value=0.03),
    st.floats(min_value=0.05, max_value=0.95),
)
def test_reference_tree_matches_quantlib_with_a_cash_dividend(
    s: float, m: float, n: int, r: float, v: float, right: Right, y: float, when: float
) -> None:
    ex_day = max(1, round(n * when))
    amount = round(s * y, 2)
    ref = _ql_option(s, s * m, n, r, v, right, True, [(ex_day, amount)], engine="fd").NPV()
    ours = binomial_american(s, s * m, n / 365, r, v, right, [CashDividend(ex_day / 365, amount)])
    assert _close(ours, ref, 5e-3, 0.01)
