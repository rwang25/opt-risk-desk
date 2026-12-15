"""Hand-worked payoffs at expiry. These define "correct" for opt_risk_desk.payoff.

Prices are per share; one contract is 100 shares. Stock legs are bought at $100.
max_loss and max_gain are positive dollars; net_premium covers option legs only
(+ credit received, - debit paid).
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal as D

from opt_risk_desk.models import (
    Amount,
    Bounded,
    OptionContract,
    OptionLeg,
    Right,
    StockLeg,
    Unbounded,
)
from opt_risk_desk.payoff import PricedLeg

EXP = date(2026, 11, 20)
LATER = date(2026, 12, 18)


def _opt(right: Right, strike: str, qty: int, price: str, expiry: date = EXP) -> PricedLeg:
    k = D(strike)
    code = "C" if right is Right.CALL else "P"
    contract = OptionContract(
        occ_symbol=f"XYZ   {expiry:%y%m%d}{code}{int(k * 1000):08d}",
        underlying="XYZ",
        right=right,
        strike=k,
        expiry=expiry,
    )
    return PricedLeg(leg=OptionLeg(contract=contract, quantity=qty), price=D(price))


def call(strike: str, qty: int, price: str, expiry: date = EXP) -> PricedLeg:
    return _opt(Right.CALL, strike, qty, price, expiry)


def put(strike: str, qty: int, price: str, expiry: date = EXP) -> PricedLeg:
    return _opt(Right.PUT, strike, qty, price, expiry)


def shares(qty: int, price: str = "100") -> PricedLeg:
    return PricedLeg(leg=StockLeg(symbol="XYZ", quantity=qty), price=D(price))


def _adjusted(p: PricedLeg) -> PricedLeg:
    assert isinstance(p.leg, OptionLeg)
    contract = p.leg.contract.model_copy(update={"adjusted": True})
    return PricedLeg(leg=p.leg.model_copy(update={"contract": contract}), price=p.price)


def b(amount: str) -> Bounded:
    return Bounded(amount=D(amount))


def up(from_price: str, per_dollar: str = "100") -> Unbounded:
    return Unbounded(from_price=D(from_price), per_dollar=D(per_dollar))


@dataclass(frozen=True)
class GoldenCase:
    name: str
    legs: list[PricedLeg]
    max_loss: Amount
    max_gain: Amount
    breakevens: list[D]
    net_premium: D


CASES: list[GoldenCase] = [
    GoldenCase("long call", [call("100", 1, "3.00")], b("300"), up("100"), [D("103")], D("-300")),
    GoldenCase("long put", [put("100", 1, "2.50")], b("250"), b("9750"), [D("97.5")], D("-250")),
    GoldenCase("naked short call", [call("110", -1, "2.00")], up("110"), b("200"), [D("112")], D("200")),
    GoldenCase("naked short put", [put("90", -1, "2.00")], b("8800"), b("200"), [D("88")], D("200")),
    GoldenCase("two naked short puts", [put("90", -2, "2.00")], b("17600"), b("400"), [D("88")], D("400")),
    GoldenCase(
        "bull call debit spread",
        [call("100", 1, "3.00"), call("105", -1, "1.20")],
        b("180"),
        b("320"),
        [D("101.80")],
        D("-180"),
    ),
    GoldenCase(
        "bear put debit spread",
        [put("100", 1, "3.10"), put("95", -1, "1.30")],
        b("180"),
        b("320"),
        [D("98.20")],
        D("-180"),
    ),
    GoldenCase(
        "bull put credit spread",
        [put("95", -1, "2.20"), put("90", 1, "0.70")],
        b("350"),
        b("150"),
        [D("93.50")],
        D("150"),
    ),
    GoldenCase(
        "bear call credit spread",
        [call("105", -1, "1.60"), call("110", 1, "0.60")],
        b("400"),
        b("100"),
        [D("106")],
        D("100"),
    ),
    GoldenCase(
        "long straddle",
        [call("100", 1, "3.00"), put("100", 1, "2.80")],
        b("580"),
        up("100"),
        [D("94.20"), D("105.80")],
        D("-580"),
    ),
    GoldenCase(
        "short straddle",
        [call("100", -1, "3.00"), put("100", -1, "2.80")],
        up("100"),
        b("580"),
        [D("94.20"), D("105.80")],
        D("580"),
    ),
    GoldenCase(
        "long strangle",
        [call("105", 1, "1.50"), put("95", 1, "1.40")],
        b("290"),
        up("105"),
        [D("92.10"), D("107.90")],
        D("-290"),
    ),
    GoldenCase(
        "short strangle",
        [call("105", -1, "1.50"), put("95", -1, "1.40")],
        up("105"),
        b("290"),
        [D("92.10"), D("107.90")],
        D("290"),
    ),
    GoldenCase(
        "iron condor",
        [put("95", -1, "1.50"), put("90", 1, "0.50"), call("105", -1, "1.40"), call("110", 1, "0.40")],
        b("300"),
        b("200"),
        [D("93"), D("107")],
        D("200"),
    ),
    GoldenCase(
        "iron butterfly",
        [put("100", -1, "2.80"), call("100", -1, "3.00"), put("95", 1, "1.00"), call("105", 1, "1.10")],
        b("130"),
        b("370"),
        [D("96.30"), D("103.70")],
        D("370"),
    ),
    GoldenCase(
        # Two credit spreads opened apart and combined;
        # brute force over $0-$1,500 in cents: low -694.00, high 306.00, zero at 706.94 and 773.06.
        "iron condor from two spreads, unequal credits",
        [put("710", -1, "7.72"), put("700", 1, "6.29"), call("770", -1, "2.86"), call("780", 1, "1.23")],
        b("694"),
        b("306"),
        [D("706.94"), D("773.06")],
        D("306"),
    ),
    GoldenCase(
        "long call butterfly",
        [call("95", 1, "6.00"), call("100", -2, "3.00"), call("105", 1, "1.10")],
        b("110"),
        b("390"),
        [D("96.10"), D("103.90")],
        D("-110"),
    ),
    GoldenCase(
        "1x2 call ratio spread",
        [call("100", 1, "3.00"), call("105", -2, "1.20")],
        up("105"),
        b("440"),
        [D("100.60"), D("109.40")],
        D("-60"),
    ),
    GoldenCase(
        "covered call (buy-write)",
        [shares(100), call("105", -1, "1.50")],
        b("9850"),
        b("650"),
        [D("98.50")],
        D("150"),
    ),
    GoldenCase(
        "protective put",
        [shares(100), put("95", 1, "1.20")],
        b("620"),
        up("95"),
        [D("101.20")],
        D("-120"),
    ),
    GoldenCase(
        "collar",
        [shares(100), put("95", 1, "1.20"), call("105", -1, "1.40")],
        b("480"),
        b("520"),
        [D("99.80")],
        D("20"),
    ),
]

# Two expiries, held to the later one with the front legs settled into shares at their strikes
# (payoff.py). Breakevens need a model, so they are empty here. Each hand-worked:
# "ITM" is the settlement where the front legs finish in the money, "OTM" where they don't.
CALENDAR_CASES: list[GoldenCase] = [
    # OTM: the Dec call alone (-120 up to 100, then unbounded up). ITM: short 100 at 100 plus the
    # Dec call, max(100 - S, 0) - 1.20 per share: -120 above 100, 9,880 at zero.
    GoldenCase(
        "long call calendar",
        [call("100", -1, "3.00"), call("100", 1, "4.20", LATER)],
        b("120"),
        up("100"),
        [],
        D("-120"),
    ),
    # ITM: 100 shares bought at 100 plus the Dec put: a protective put, unbounded up. OTM: the
    # Dec put alone, at worst -110.
    GoldenCase(
        "long put calendar",
        [put("100", -1, "2.80"), put("100", 1, "3.90", LATER)],
        b("110"),
        up("100"),
        [],
        D("-110"),
    ),
    # Long strike the worse one: ITM is short 100 at 100 plus the Dec 105 call, -5 per share at
    # 105 and above, +0.60 credit: -440, the 500 gap less the credit.
    GoldenCase(
        "call diagonal, later strike higher",
        [call("100", -1, "3.00"), call("105", 1, "2.40", LATER)],
        b("440"),
        up("105"),
        [],
        D("60"),
    ),
    # Long strike the better one: ITM is short 100 at 105 plus the Dec 100 call, at least +5 per
    # share; OTM is the Dec 100 call alone, -300 at worst.
    GoldenCase(
        "call diagonal, later strike lower",
        [call("105", -1, "1.50"), call("100", 1, "4.50", LATER)],
        b("300"),
        up("100"),
        [],
        D("-300"),
    ),
    # OTM leaves the Dec call short alone: unbounded above 100. ITM is 100 shares bought at 100
    # and the Dec call sold: a covered call, +120 at best.
    GoldenCase(
        "reverse call calendar",
        [call("100", 1, "3.00"), call("100", -1, "4.20", LATER)],
        up("100"),
        b("120"),
        [],
        D("120"),
    ),
    # ITM: the Nov put exercised into 100 shares short at 100 plus the Dec put sold, a short call
    # in effect: unbounded above 100. OTM: the Dec put short alone, -9,890 at zero.
    GoldenCase(
        "reverse put calendar",
        [put("100", 1, "2.80"), put("100", -1, "3.90", LATER)],
        up("100"),
        b("110"),
        [],
        D("110"),
    ),
    # Below 95: 100 shares bought at 95 with both Dec longs, rising 200 a dollar above 105.
    # Between: both Dec longs, -160 between their strikes. Above 105: short 100 at 105 with both.
    GoldenCase(
        "double calendar",
        [
            put("95", -1, "1.50"),
            put("95", 1, "2.30", LATER),
            call("105", -1, "1.40"),
            call("105", 1, "2.20", LATER),
        ],
        b("160"),
        up("105", "200"),
        [],
        D("-160"),
    ),
]

THIRD = date(2027, 1, 15)

# Out of scope: must raise UnsupportedStructure rather than return numbers.
UNSUPPORTED: list[tuple[str, list[PricedLeg]]] = [
    (
        "three expiries",
        [call("100", -1, "3.00"), call("100", 1, "4.20", LATER), call("100", 1, "5.00", THIRD)],
    ),
    (
        "two underlyings",
        [call("100", 1, "3.00"), PricedLeg(leg=StockLeg(symbol="ABC", quantity=100), price=D("50"))],
    ),
    ("adjusted contract", [_adjusted(call("100", -1, "3.00"))]),
]
