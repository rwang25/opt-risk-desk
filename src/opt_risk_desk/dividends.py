"""Dividends inside an option's life: declared ones, plus a projection for undeclared ones.

Most companies declare a dividend only a few weeks before it goes ex, so an option expiring
in three months usually spans a dividend nobody has declared yet. Leaving it out would
overprice calls and underprice puts. The projection repeats the last dividend's amount at the
median spacing of the last four ex-dates (about 91 days for a quarterly payer), marked
"projected", until `until`. A stock with fewer than two past dividends gets no projection.
"""

from collections.abc import Sequence
from datetime import date, timedelta
from itertools import pairwise
from statistics import median

from opt_risk_desk.models import Dividend

_SPACINGS = 4
_TOO_SOON = 0.5  # a projection never lands closer than half a spacing after a declared one


def dividends_until(history: Sequence[Dividend], today: date, until: date) -> list[Dividend]:
    """Declared dividends going ex after today and by `until`, then projected ones after them."""
    past = sorted(history, key=lambda d: d.ex_date)
    ahead = [d for d in past if today < d.ex_date <= until]
    if len(past) < 2:
        return ahead
    recent = past[-(_SPACINGS + 1) :]
    spacing = median((b.ex_date - a.ex_date).days for a, b in pairwise(recent))
    if spacing < 20:  # monthly or irregular payers: don't guess
        return ahead
    last = past[-1]
    step = timedelta(days=round(spacing))
    nxt = last.ex_date + step
    while nxt <= until:
        if nxt > today and (nxt - last.ex_date).days >= _TOO_SOON * spacing:
            ahead.append(Dividend(symbol=last.symbol, ex_date=nxt, amount=last.amount, status="projected"))
        nxt += step
    return ahead
