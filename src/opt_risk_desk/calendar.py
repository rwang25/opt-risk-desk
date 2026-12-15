"""Market hours, trading days, holidays and early closes (NYSE calendar)."""
# exchange_calendars returns pandas objects; keep that untyped surface in this module.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from datetime import UTC, date, datetime, time, timedelta
from functools import cache
from zoneinfo import ZoneInfo

import exchange_calendars as xcals  # type: ignore[import-untyped]

NEW_YORK = ZoneInfo("America/New_York")


@cache
def _nyse() -> xcals.ExchangeCalendar:
    return xcals.get_calendar("XNYS")


def is_market_open(at: datetime) -> bool:
    """True during the regular session, honoring holidays and early closes."""
    if at.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return bool(_nyse().is_open_on_minute(at))


def is_trading_day(day: date) -> bool:
    return bool(_nyse().is_session(day.isoformat()))


def trading_days_between(start: date, end: date) -> int:
    """Trading sessions strictly after start and up to and including end."""
    if end <= start:
        return 0
    sessions = _nyse().sessions_in_range(start.isoformat(), end.isoformat())
    return sum(1 for s in sessions if s.date() > start)


def add_trading_days(start: date, n: int) -> date:
    """The n-th trading session after start (start itself need not be a session)."""
    if n <= 0:
        return start
    sessions = _nyse().sessions_window(_nyse().date_to_session(start.isoformat(), "previous"), n + 1)
    return date.fromisoformat(str(sessions[-1])[:10])


def previous_trading_day(day: date) -> date:
    """The last trading session strictly before `day`."""
    return date.fromisoformat(
        str(_nyse().date_to_session((day - timedelta(days=1)).isoformat(), "previous"))[:10]
    )


def monthly_expiry(year: int, month: int) -> date:
    """The month's standard expiry: the third Friday, or the session before it when the Friday
    is a holiday (Good Friday, Juneteenth)."""
    first = date(year, month, 1)
    friday = first + timedelta(days=(4 - first.weekday()) % 7 + 14)
    return friday if is_trading_day(friday) else previous_trading_day(friday)


def trading_days_before(day: date, n: int) -> date:
    """The n-th trading session before `day`; `day` itself for n = 0."""
    for _ in range(n):
        day = previous_trading_day(day)
    return day


@cache  # the calendar is fixed for the process; pricing asks for the same few days hundreds of times
def session_close(day: date) -> datetime:
    """When the regular session on `day` closes (13:00 on early-close days), as UTC.

    Not a trading day: 16:00 New York that day, so option expiries keep a definite time."""
    if is_trading_day(day):
        return _nyse().session_close(day.isoformat()).to_pydatetime()
    return datetime.combine(day, time(16), tzinfo=NEW_YORK).astimezone(UTC)


def previous_close(at: datetime) -> datetime:
    """The most recent regular-session close at or before `at`, as UTC."""
    if at.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    day = at.astimezone(NEW_YORK).date()
    close = session_close(day)
    if is_trading_day(day) and close <= at:
        return close
    session = _nyse().date_to_session(day.isoformat(), "previous")
    if is_trading_day(day):  # before today's close: yesterday's session
        session = _nyse().previous_session(session)
    return _nyse().session_close(session).to_pydatetime()


def session_open(day: date) -> datetime:
    """When the regular session on `day` opens, as UTC; `day` must be a trading day."""
    return _nyse().session_open(day.isoformat()).to_pydatetime()


def open_minutes_between(start: datetime, end: datetime) -> float:
    """Minutes of regular sessions between two moments, honoring holidays and early closes."""
    if end <= start:
        return 0.0
    first, last = start.astimezone(NEW_YORK).date(), end.astimezone(NEW_YORK).date()
    total = 0.0
    for s in _nyse().sessions_in_range(first.isoformat(), last.isoformat()):
        day = date.fromisoformat(str(s)[:10])
        lo, hi = max(start, session_open(day)), min(end, session_close(day))
        if hi > lo:
            total += (hi - lo).total_seconds() / 60
    return total
