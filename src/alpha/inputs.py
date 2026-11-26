"""Session-aligned, read-only inputs to as-of factor calculations."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..contracts import EligibilityRow, MARKET_COLUMNS, MarketRow
from ..data.processing import previous_sessions
from ..data.universe import normalize_symbol

if TYPE_CHECKING:
    from ..data.bundle import DataBundle


@dataclass(frozen=True)
class FactorObservation:
    market: Mapping | None
    invalid: bool
    eligible: bool | None
    available_on: date | None

    @property
    def observed(self) -> bool:
        return self.market is not None


@dataclass(frozen=True)
class FactorInputs:
    sessions: tuple[date, ...]
    tickers: tuple[str, ...]
    observations: Mapping[tuple[date, str], FactorObservation]
    input_fields: frozenset[str]

    @classmethod
    def from_market(cls, market: Sequence[MarketRow], sessions: Sequence[date], *,
                    tickers: Sequence[str], invalid_keys: set[tuple[date, str]],
                    eligibility: Sequence[EligibilityRow],
                    availability: Mapping[tuple[date, str], date | None] | None = None):
        session_index = previous_sessions(sessions)
        ticker_tuple = tuple(sorted(tickers))
        if (not ticker_tuple or len(set(ticker_tuple)) != len(ticker_tuple)
                or any(normalize_symbol(t) != t for t in ticker_tuple)):
            raise ValueError("Factor universe must contain unique canonical tickers.")
        eligible = {}
        for row in eligibility:
            key = row["date"], row["ticker"]
            if key in eligible or type(row["eligible"]) is not bool:
                raise ValueError("Eligibility keys must be unique with boolean values.")
            eligible[key] = row["eligible"]
        observations = {}
        fields = set(MARKET_COLUMNS)
        for row in market:
            day, ticker = row["date"], row["ticker"]
            key = day, ticker
            if type(day) is not date or ticker not in ticker_tuple or key in observations:
                raise ValueError("Factor market keys must be unique canonical dates and universe tickers.")
            if key not in eligible:
                raise ValueError(f"Missing historical eligibility for {key}.")
            available = day if availability is None else availability.get(key)
            if available is not None and (type(available) is not date or available < day):
                raise ValueError("Bar availability cannot precede its observation session.")
            observations[key] = FactorObservation(
                MappingProxyType(dict(row)), key in invalid_keys or day not in session_index,
                eligible[key], available)
            fields.intersection_update(row)
        if not invalid_keys.issubset(observations) or set(eligible) != set(observations):
            raise ValueError("Quality and eligibility keys must refer to supplied market observations.")
        return cls(tuple(sessions), ticker_tuple, MappingProxyType(observations), frozenset(fields))

    @classmethod
    def from_bundle(cls, bundle: "DataBundle"):
        """Use constituents only. SPY remains a benchmark unless explicitly requested."""
        tickers = {row["ticker"] for row in bundle.universe["records"]}
        market = [row for row in bundle.processed.market if row["ticker"] in tickers]
        eligibility = [row for row in bundle.processed.eligibility if row["ticker"] in tickers]
        invalid = {(date.fromisoformat(issue["date"]), issue["ticker"])
                   for issue in bundle.processed.quality["issues"]
                   if issue["handling"] == "retain_exclude" and issue["ticker"] in tickers}
        return cls.from_market(market, bundle.sessions, tickers=sorted(tickers),
                               invalid_keys=invalid, eligibility=eligibility)


@dataclass(frozen=True)
class FactorWindow:
    """Trailing exchange-session window, bounded at the current bar's close."""
    sessions: tuple[date, ...]
    tickers: tuple[str, ...]
    observations: Mapping[tuple[date, str], FactorObservation]
    ready_tickers: tuple[str, ...]
    required_inputs: tuple[str, ...]

    @property
    def as_of(self) -> date:
        return self.sessions[-1]

    def observation(self, day: date, ticker: str) -> FactorObservation:
        if day not in self.sessions or ticker not in self.tickers:
            raise ValueError("Observation is outside the calculation window.")
        return self.observations.get((day, ticker), FactorObservation(None, False, None, None))

    def series(self, ticker: str, field: str) -> tuple[float | None, ...]:
        if field not in self.required_inputs:
            raise ValueError("Factor accessed an undeclared input field.")
        values = []
        for day in self.sessions:
            observation = self.observation(day, ticker)
            value = observation.market.get(field) if observation.market is not None else None
            usable = (not observation.invalid and observation.available_on is not None
                      and observation.available_on <= self.as_of
                      and type(value) in (int, float) and isfinite(value))
            values.append(float(value) if usable else None)
        return tuple(values)

    def cross_section(self, field: str) -> Mapping[str, float]:
        return MappingProxyType({
            ticker: value for ticker in self.ready_tickers
            if self.observation(self.as_of, ticker).eligible is True
            and (value := self.series(ticker, field)[-1]) is not None
        })
