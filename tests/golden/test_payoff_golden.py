"""Every golden case must match exactly."""

import pytest

from opt_risk_desk.payoff import UnsupportedStructure, analyze

from .cases import CALENDAR_CASES, CASES, UNSUPPORTED, GoldenCase


@pytest.mark.parametrize("case", [*CASES, *CALENDAR_CASES], ids=lambda c: c.name)
def test_golden_payoff(case: GoldenCase) -> None:
    result = analyze(case.legs)
    assert result.max_loss == case.max_loss
    assert result.max_gain == case.max_gain
    assert result.breakevens == case.breakevens
    assert result.net_premium == case.net_premium


def test_no_legs_are_refused() -> None:
    with pytest.raises(UnsupportedStructure):
        analyze([])


@pytest.mark.parametrize("name,legs", UNSUPPORTED, ids=[n for n, _ in UNSUPPORTED])
def test_unsupported_structures_are_refused(name: str, legs: list[object]) -> None:
    with pytest.raises(UnsupportedStructure):
        analyze(legs)  # type: ignore[arg-type]
