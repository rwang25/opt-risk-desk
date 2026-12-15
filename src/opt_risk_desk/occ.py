"""OCC option symbols: root, YYMMDD expiry, C or P, strike x 1000 in eight digits.

Brokers send them compact ("AAPL261120C00192500"); the models keep the padded OCC form
("AAPL  261120C00192500") so one contract always has one symbol.
"""

import re
from datetime import date
from decimal import Decimal

from opt_risk_desk.models import OptionContract, Right

_OCC = re.compile(r"([A-Z0-9.]{1,6}) *(\d{2})(\d{2})(\d{2})([CP])(\d{8})")


def parse_occ(symbol: str) -> OptionContract:
    """The contract an OCC symbol names. The root is taken as the underlying."""
    match = _OCC.fullmatch(symbol)
    if match is None:
        raise ValueError(f"not an OCC option symbol: {symbol!r}")
    root, yy, mm, dd, right, strike = match.groups()
    return OptionContract(
        occ_symbol=f"{root:<6}{yy}{mm}{dd}{right}{strike}",
        underlying=root,
        right=Right.CALL if right == "C" else Right.PUT,
        strike=Decimal(strike) / 1000,
        expiry=date(2000 + int(yy), int(mm), int(dd)),
    )
