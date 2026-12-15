"""Hypothesis settings for the property tests.

No per-example deadline: the first call into QuantLib or a cold tree can take longer than
Hypothesis's default 200 ms on a busy machine, which fails a correct test. Correctness is
what these tests check.
"""

from hypothesis import settings

settings.register_profile("opt_risk_desk", deadline=None)
settings.load_profile("opt_risk_desk")
