"""Risk-free rate for each expiry from the snapshot's rate curve.

Linear in tenor between the curve's points and flat beyond them, so a 36-day option uses a
rate between the 1-month and 2-month yields, and a flat configured rate stays flat.
"""

from itertools import pairwise

from opt_risk_desk.models import MarketSnapshot, RateCurve


def rate_at(curve: RateCurve, years: float) -> float:
    points = curve.points
    if years <= points[0].years:
        return points[0].rate
    for a, b in pairwise(points):
        if years <= b.years:
            return a.rate + (b.rate - a.rate) * (years - a.years) / (b.years - a.years)
    return points[-1].rate


def snapshot_rate(snapshot: MarketSnapshot, years: float) -> float:
    return rate_at(snapshot.rates, years)
