"""Rounding money to the cent, shared by every module that turns numbers into Money."""

from decimal import ROUND_HALF_EVEN, Decimal

CENT = Decimal("0.01")


def cents(x: Decimal) -> Decimal:
    return x.quantize(CENT, ROUND_HALF_EVEN)


def usd(x: float) -> Decimal:
    """A float from the pricing math, as dollars to the cent."""
    return cents(Decimal(repr(x)))
