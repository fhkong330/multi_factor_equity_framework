"""Reusable exchange sessions and monthly signal dates."""
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime
from importlib.metadata import version
from zoneinfo import ZoneInfo

from .config import CONFIG, ResearchConfig


@dataclass(frozen=True)
class MonthlyRebalance:
    signal_date: date
    execution_date: date | None = None


class ExchangeCalendar:
    """NYSE adapter bounded by the installed exchange calendar's schedule."""

    def __init__(self, config: ResearchConfig = CONFIG):
        if config.exchange_calendar != "XNYS":
            raise ValueError("The initial data pipeline supports XNYS only.")
        try:
            import exchange_calendars
        except ModuleNotFoundError as error:
            if error.name != "exchange_calendars":
                raise
            raise RuntimeError("Install exchange-calendars from requirements.txt to use the NYSE calendar.") from None
        self._calendar = exchange_calendars.get_calendar(config.exchange_calendar)
        self.identity = {"library": "exchange-calendars", "version": version("exchange-calendars"),
                         "calendar": config.exchange_calendar}

    def sessions(self, start: date, end: date) -> tuple[date, ...]:
        if type(start) is not date or type(end) is not date or start > end:
            raise ValueError("Calendar range requires ordered date values.")
        first, last = self._calendar.first_session.date(), self._calendar.last_session.date()
        if start < first or end > last:
            raise ValueError(f"Calendar range {start} to {end} is outside supported dates {first} to {last}.")
        return tuple(label.date() for label in self._calendar.sessions_in_range(start.isoformat(), end.isoformat()))


def monthly_rebalance_schedule(sessions: tuple[date, ...], end: date, *,
                               as_of: date | None = None) -> tuple[MonthlyRebalance, ...]:
    """Select last sessions in calendar months fully covered through their end.

    Sessions must be the complete exchange schedule for the requested range.
    """
    today = as_of if as_of is not None else datetime.now(ZoneInfo("America/New_York")).date()
    last_by_month = {}
    previous = None
    for session in sessions:
        if type(session) is not date or session > end or (previous is not None and session <= previous):
            raise ValueError("Rebalance sessions must be unique, ordered dates within the requested range.")
        last_by_month[session.year, session.month] = session
        previous = session
    return tuple(
        MonthlyRebalance(session)
        for (year, month), session in last_by_month.items()
        if (month_end := date(year, month, monthrange(year, month)[1])) <= end and month_end < today
    )
